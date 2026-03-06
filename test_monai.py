import os
import shutil
import tempfile
import time
import matplotlib.pyplot as plt
from monai.apps import DecathlonDataset
from monai.config import print_config
from monai.data import DataLoader, decollate_batch
import numpy as np
import SimpleITK as sitk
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
from networks.CrossSeg3D_SwinVit_NPEmbedding import CrossSeg3D
import torch
import config
from dataset.dataset_train import Train_Dataset
from dataset.dataset_val import Valid_Dataset
from dataset.dataset_test import Test_Dataset
from torch.nn.modules.loss import CrossEntropyLoss
# use amp to accelerate training
scaler = torch.cuda.amp.GradScaler()
# enable cuDNN benchmark
torch.backends.cudnn.benchmark = True

# define inference method
def inference(input,query):
    def _compute(input,query):
        return sliding_window_inference(
                inputs=input,
                querys=query,
                roi_size=(128, 128, 128),
                sw_batch_size=1,
                predictor=model,
                overlap=0.5,
            )

    if VAL_AMP:
        with torch.cuda.amp.autocast():
            return _compute(input,query)
    else:
        return _compute(input,query)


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

    save_name = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\NP_SwinViT"
    save_path = os.path.join('.\experiments', save_name)
    if not os.path.exists(os.path.join(save_path,"result")): os.mkdir(os.path.join(save_path,"result"))
    VAL_AMP = True

    test_ds = Test_Dataset(args.test_path, args.crop_size, True)
    test_loader = DataLoader(dataset=test_ds, batch_size=1, shuffle=False)

    # standard PyTorch program style: create SegResNet, DiceLoss and Adam optimizer
    device = torch.device("cuda:0")

    model = CrossSeg3D(feature_channel=32, num_layers=4).to(device)
    # model = torch.nn.DataParallel(model, [0])
    ckpt = torch.load('{}/latest_metric_model.pth'.format(save_path))
    model.load_state_dict(ckpt)
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    model.eval()
    with torch.no_grad():
        for index, test_data in tqdm(enumerate(test_loader), total=len(test_loader)):
            test_inputs, test_labels, test_query, file_name = (
                test_data[0].to(device),
                test_data[1].to(device),
                test_data[2].to(device),
                test_data[3]
            )
            print(test_query)
            test_outputs = inference(test_inputs, test_query)
            test_outputs = [post_trans(i) for i in decollate_batch(test_outputs)]
            dice = Dice_calculate(test_outputs[0][1:],test_labels)
            print(dice)
            image_num = np.array(test_outputs[0][1].detach().cpu())
            image = sitk.GetImageFromArray(image_num)
            sitk.WriteImage(image,os.path.join(save_path,"result",file_name[0].split('\\')[-1]+"_"+str(test_data[2].item()+1)+".nii.gz"))




