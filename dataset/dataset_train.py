from torch.utils.data import DataLoader
import os
import random
import numpy as np
import SimpleITK as sitk
from torch.utils.data import Dataset as dataset
from .transforms import Compose, RandomFlip_LR, RandomFlip_UD, RandomCrop
import torch

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
    Orientationd, Spacingd, ScaleIntensityRanged, CropForegroundd,
    ConcatItemsd, DeleteItemsd, RandFlipd, RandSpatialCropd
)
from monai.config import KeysCollection

class Train_Dataset(dataset):
    def __init__(self, train_path, crop_size, random_label=False,random_modal=False):
        self.train_path = train_path
        self.crop_size = crop_size
        self.random_label = random_label
        self.random_modal = random_modal

        self.filename_list = self.load_file_name_list(self.train_path)

        self.transforms = Compose([
                RandomCrop(self.crop_size),
                RandomFlip_LR(prob=0.5),
                RandomFlip_UD(prob=0.5),
            ])

    def __getitem__(self, index):
        image_path = os.path.join(self.filename_list[index], "image")
        image_list = sorted(os.listdir(image_path))
        label_path = os.path.join(self.filename_list[index], "label")
        label_list = sorted(os.listdir(label_path))
        #print(image_path)

        image_1 = sitk.ReadImage(os.path.join(image_path,image_list[0]))
        image_num_1 = np.expand_dims(sitk.GetArrayFromImage(image_1),axis=0)
        image_num_1 = image_num_1.astype(np.float32) / np.max(image_num_1)
        image_2 = sitk.ReadImage(os.path.join(image_path, image_list[1]))
        image_num_2 = np.expand_dims(sitk.GetArrayFromImage(image_2),axis=0)
        image_num_2 = image_num_2.astype(np.float32) / np.max(image_num_2)
        # image_3 = sitk.ReadImage(os.path.join(image_path, image_list[2]))
        # image_num_3 = np.expand_dims(sitk.GetArrayFromImage(image_3),axis=0)
        # image_num_3 = image_num_3.astype(np.float32) / np.max(image_num_3)
        # image_4 = sitk.ReadImage(os.path.join(image_path, image_list[3]))
        # image_num_4 = np.expand_dims(sitk.GetArrayFromImage(image_4),axis=0)
        # image_num_4 = image_num_4.astype(np.float32) / np.max(image_num_4)

        image_num = np.concatenate([image_num_1,image_num_2])
        # print(image_num.shape)
        if self.random_label:
            label_random = random.randint(1, 14)
            # print(os.path.join(label_path, str(label_random)+".nii.gz"))
            label_image = sitk.ReadImage(os.path.join(label_path, str(label_random)+".nii.gz"))
            label_num = sitk.GetArrayFromImage(label_image)
            image_num = torch.from_numpy(image_num)
            label_num = torch.from_numpy(label_num.astype(np.float32)).unsqueeze(0)
            query_num = label_random - 1
            query_num = torch.from_numpy(np.array([query_num]))
        else:
            label_random = 0
            label_image = sitk.ReadImage(os.path.join(label_path, label_list[label_random]))
            label_num = sitk.GetArrayFromImage(label_image)
            image_num = torch.from_numpy(image_num)
            label_num = torch.from_numpy(label_num.astype(np.float32)).unsqueeze(0)
            query_num = 0
            query_num = torch.from_numpy(np.array([query_num]))

        if self.transforms:
            # print(image_num.shape,label_num.shape)
            image_num, label_num = self.transforms(image_num, label_num)
        #print(image_num.shape)
        return image_num, label_num.squeeze(0), query_num

    def __len__(self):
        return len(self.filename_list)

    def load_file_name_list(self,file_path ):
        file_name_list = []
        with open(file_path, 'r') as file_to_read:
            while True:
                lines = file_to_read.readline().strip()  # 整行读取数据
                if not lines:
                    break
                file_name_list.append(lines.split('\n')[0])
        return file_name_list

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    train_ds = Train_Dataset(r"C:\Users\HLX\Desktop\Additional Modelity\Seg\data\BraTS2023\valid.txt",
                             128,
                             random_label=True)

    # 定义数据加载
    train_dl = DataLoader(train_ds, 1, False, num_workers=1)

    for j, (data,label,query) in enumerate(train_dl):
        print(j,data.size(),label.size(),query)
        # plt.figure("image", (24, 6))
        # for i in range(4):
        #     plt.subplot(1, 4, i + 1)
        #     plt.title(f"image channel {i}")
        #     plt.imshow(data[0,i, :, :, 40].detach().cpu(), cmap="gray")
        #     image = sitk.GetImageFromArray(data[0,i, :, :, :].detach().cpu())
        #     sitk.WriteImage(image,str(i)+'.nii.gz')
        # plt.show()
        # for i in range(1):
        #     plt.subplot(1, 3, i + 1)
        #     plt.title(f"label channel {i}")
        #     plt.imshow(label[0, :, :, 40].detach().cpu())
        #     image = sitk.GetImageFromArray(label[0, :, :, :].detach().cpu())
        #     sitk.WriteImage(image, 'label.nii.gz')
        # plt.show()
        # break
