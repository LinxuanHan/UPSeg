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
from networks.CrossSeg3D import CrossSeg3D
from networks.CoTr import ResTranUnet
from networks.ResUNet import ResUNet
from networks.UNet import UNet
from networks.DFMNet import DMFNet
from networks.Deeplabv3 import deeplabv3_resnet50
from networks.UnetPP import UnetPlusPlus
from networks.TransUNet import CONFIGS
from networks.TransUNet import VisionTransformer
from networks.CrossSeg import CrossSeg2D
import torch
import config
from dataset.dataset_train import Train_Dataset
from dataset.dataset_val import Valid_Dataset
from dataset.dataset_test_missing import Test_Dataset
from torch.nn.modules.loss import CrossEntropyLoss
# use amp to accelerate training
scaler = torch.amp.GradScaler()
# enable cuDNN benchmark
torch.backends.cudnn.benchmark = True

# define inference method
def inference(input):
    def _compute(input):
        return sliding_window_inference(
                inputs=input,
                roi_size=(64, 64),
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
    for i in range(4):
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

    save_name = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\TransUNet_BraTS2023_64_5_64_2_200_0.0001_Softmax_4Cls_NoBackground"
    save_path = os.path.join('.\experiments', save_name)
    VAL_AMP = True

    config_vit = CONFIGS['R50-ViT-B_16']
    config_vit.n_skip = 3
    config_vit.patches.grid = (int(64 / 16), int(64 / 16))
    # standard PyTorch program style: create SegResNet, DiceLoss and Adam optimizer
    device = torch.device("cuda:0")
    model = VisionTransformer(config_vit, img_size=64, num_classes=4).to(device)
    ckpt = torch.load('{}/latest_metric_model.pth'.format(save_path))
    model.load_state_dict(ckpt)
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    post_trans = Compose([Activations(softmax=True), AsDiscrete(threshold=0.5)])

    for Miss_id in range(1, 16):
        if not os.path.exists(os.path.join(save_path, str(Miss_id))): os.mkdir(os.path.join(save_path, str(Miss_id)))
        test_ds = Test_Dataset(args.test_path, args.crop_size, True, Miss_id=Miss_id)
        test_loader = DataLoader(dataset=test_ds, batch_size=1, shuffle=False)
        model.eval()
        with torch.no_grad():
            for index, test_data in tqdm(enumerate(test_loader), total=len(test_loader)):
                test_inputs, test_labels, test_query, file_name = (
                    test_data[0].to(device),
                    test_data[1].to(device),
                    test_data[2].to(device),
                    test_data[3]
                )
                test_labels = one_hot_encoder(test_labels)
                B, C, D, H, W = test_inputs.size()
                B, O, D, H, W = test_labels.size()
                test_inputs = test_inputs.permute(1, 0, 2, 3, 4).contiguous().view(C, B * D, H, W).permute(1, 0, 2, 3)
                test_labels = test_labels.permute(1, 0, 2, 3, 4).contiguous().view(O, B * D, H, W).permute(1, 0, 2, 3)

                test_outputs = inference(test_inputs)
                test_outputs = [post_trans(i) for i in decollate_batch(test_outputs)]
                dice = Dice_calculate(test_outputs[0],test_labels)
                print(dice)
                for i in range(len(test_outputs)):
                    test_outputs[i] = np.array(torch.argmax(test_outputs[i],dim=0).detach().cpu())
                image_num = np.array(test_outputs)
                print(image_num.shape)
                image = sitk.GetImageFromArray(image_num.astype(np.uint8))
                sitk.WriteImage(image,os.path.join(save_path,"result",file_name[0].split('\\')[-1]+".nii.gz"))
                # break