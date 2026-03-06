import os
import shutil
import tempfile
import time
import matplotlib.pyplot as plt
from monai.apps import DecathlonDataset
from monai.config import print_config
from monai.data import DataLoader, decollate_batch
from monai.handlers.utils import from_engine
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    Activations,
    Activationsd,
    AsDiscrete,
    AsDiscreted,
    Compose,
    Invertd,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    Spacingd,
    EnsureTyped,
    EnsureChannelFirstd,
)
from monai.utils import set_determinism
from tqdm import tqdm
from networks.CrossSeg3D import CrossSeg3D
from networks.SlimUNETR import SlimUNETR

from monai.networks.nets import UNETR
import torch
import config
from dataset.dataset_train import Train_Dataset
from dataset.dataset_val import Valid_Dataset
from torch.nn.modules.loss import CrossEntropyLoss
# use amp to accelerate training
scaler = torch.cuda.amp.GradScaler()
# enable cuDNN benchmark
torch.backends.cudnn.benchmark = True

# define inference method
def inference(input):
    def _compute(input):
        return sliding_window_inference(
                inputs=input,
                roi_size=(16, 16, 16),
                sw_batch_size=1,
                predictor=model,
                overlap=0.5,
            )
    if VAL_AMP:
        with torch.cuda.amp.autocast():
            return _compute(input)
    else:
        return _compute(input)

def one_hot_encoder(input_tensor):
    tensor_list = []
    for i in range(2):
        temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
        tensor_list.append(temp_prob.unsqueeze(1))
    output_tensor = torch.cat(tensor_list, dim=1)
    return output_tensor.float()

def Dice_calculate(A,B):
    intersection = torch.sum(A * B)
    denominator = torch.sum(A + B)
    dice = (2.0 * intersection) / (denominator + 1e-5)
    return dice

if __name__ == "__main__":
    torch.manual_seed(3407)
    args = config.args

    save_name = "UNETR" + "LungasMRI_" + str(args.feature_channel)
    save_name = save_name + "_" + str(args.num_layer)
    save_name = save_name + "_" + str(args.crop_size)
    save_name = save_name + "_" + str(args.batch_size)
    save_name = save_name + "_" + str(args.epochs)
    save_name = save_name + "_" + str(args.lr)
    save_name = save_name + "_Softmax_4Cls_NoBackground"
    save_path = os.path.join('.\experiments', save_name)
    if not os.path.exists(save_path): os.mkdir(save_path)

    max_epochs = args.epochs
    val_interval = 1
    VAL_AMP = True

    train_ds = Train_Dataset(args.train_path, args.crop_size,False)
    train_loader = DataLoader(dataset=train_ds,batch_size=2,shuffle=True)
    valid_ds = Valid_Dataset(args.valid_path, args.crop_size,False)
    val_loader = DataLoader(dataset=valid_ds,batch_size=1,shuffle=False)

    # standard PyTorch program style: create SegResNet, DiceLoss and Adam optimizer
    device = torch.device("cuda:0")
    model = UNETR(
        in_channels=2,
        out_channels=2,
        img_size=(16, 16, 16),
        feature_size=16,
        hidden_size=768,
        mlp_dim=3072,
        num_heads=12,
        norm_name="instance",
        res_block=True,
        dropout_rate=0.0,
    ).to(device)

    if os.path.exists('{}/latest_metric_model.pth'.format(save_path)):
        ckpt = torch.load('{}/latest_metric_model.pth'.format(save_path))
        model.load_state_dict(ckpt)
    loss_function = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, include_background=True, softmax=True, sigmoid=False)
    ce_loss = CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), 0.0001, weight_decay=1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    dice_metric = DiceMetric(include_background=True, reduction="mean")
    dice_metric_batch = DiceMetric(include_background=True, reduction="mean_batch")

    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    best_metric = -1
    best_metric_epoch = -1
    best_metrics_epochs_and_time = [[], [], []]
    epoch_loss_values = []
    metric_values = []
    metric_values_tc = []
    metric_values_wt = []
    metric_values_et = []


    total_start = time.time()
    for epoch in range(max_epochs):
        epoch_start = time.time()
        print("-" * 10)
        print(f"epoch {epoch + 1}/{max_epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        for index,batch_data in tqdm(enumerate(train_loader), total=len(train_loader)):
            step_start = time.time()
            step += 1
            inputs, labels, querys = (
                batch_data[0].to(device),
                batch_data[1].to(device),
                batch_data[2].to(device),
            )
            labels = one_hot_encoder(labels)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss_dice = loss_function(outputs, labels)
                loss_ce = ce_loss(outputs, labels)
                loss = 0.5 * loss_dice + 0.5 * loss_ce
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            # print(
            #     f"{step}/{len(train_ds) // train_loader.batch_size}"
            #     f", train_loss: {loss.item():.4f}"
            #     f", step time: {(time.time() - step_start):.4f}"
            # )
        lr_scheduler.step()
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")

        if (epoch + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                val_dice_sum = 0
                for index,val_data in tqdm(enumerate(val_loader), total=len(val_loader)):
                    val_inputs, val_labels, val_query = (
                        val_data[0].to(device),
                        val_data[1].to(device),
                        val_data[2].to(device),
                    )
                    val_outputs = inference(val_inputs)
                    val_outputs = [post_trans(i) for i in decollate_batch(val_outputs)]
                    val_labels = one_hot_encoder(val_labels)
                    dice = Dice_calculate(val_outputs[0],val_labels)
                    val_dice_sum += dice

                metric = val_dice_sum/len(val_loader)
                metric_values.append(metric)


                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    torch.save(
                        model.state_dict(),
                        os.path.join(save_path, "best_metric_model.pth"),
                    )
                    print("saved new best metric model")
                print(
                    f"current epoch: {epoch + 1} current mean dice: {metric:.4f}"
                    # f" bg: {metric_bg:.4f} label: {metric_label:.4f} "
                     f" all_dice : {metric:.4f}"
                    f"\nbest mean dice: {best_metric:.4f}"
                    f" at epoch: {best_metric_epoch}"
                )
            torch.save(
                model.state_dict(),
                os.path.join(save_path, "latest_metric_model.pth"),
            )
        print(f"time consuming of epoch {epoch + 1} is: {(time.time() - epoch_start):.4f}")
    total_time = time.time() - total_start

    print(f"train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}, total time: {total_time}.")

