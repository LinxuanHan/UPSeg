from torch.utils.data import DataLoader
import os
import random
import numpy as np
import SimpleITK as sitk
from torch.utils.data import Dataset as dataset
import torch

class Test_Dataset(dataset):
    def __init__(self, train_path, crop_size, random_label=False,random_modal=False,Miss_id=1):
        self.train_path = train_path
        self.crop_size = crop_size
        self.random_label = random_label
        self.random_modal = random_modal
        self.Miss_id = Miss_id

        self.filename_list = self.load_file_name_list(self.train_path)

        self.transforms = False
        # self.transforms = Compose([
        #     RandomCrop(self.crop_size),
        #     RandomFlip_LR(prob=0.5),
        #     RandomFlip_UD(prob=0.5),
        # ])

    def __getitem__(self, index):
        image_path = os.path.join(self.filename_list[index], "image")
        image_list = os.listdir(image_path)
        label_path = os.path.join(self.filename_list[index], "label")
        label_list = os.listdir(label_path)

        image_1 = sitk.ReadImage(os.path.join(image_path, image_list[0]))
        image_num_1 = np.expand_dims(sitk.GetArrayFromImage(image_1), axis=0)
        image_num_1 = image_num_1.astype(np.float32) / np.max(image_num_1)
        image_2 = sitk.ReadImage(os.path.join(image_path, image_list[1]))
        image_num_2 = np.expand_dims(sitk.GetArrayFromImage(image_2), axis=0)
        image_num_2 = image_num_2.astype(np.float32) / np.max(image_num_2)
        image_3 = sitk.ReadImage(os.path.join(image_path, image_list[2]))
        image_num_3 = np.expand_dims(sitk.GetArrayFromImage(image_3), axis=0)
        image_num_3 = image_num_3.astype(np.float32) / np.max(image_num_3)
        image_4 = sitk.ReadImage(os.path.join(image_path, image_list[3]))
        image_num_4 = np.expand_dims(sitk.GetArrayFromImage(image_4), axis=0)
        image_num_4 = image_num_4.astype(np.float32) / np.max(image_num_4)
        tmp = np.zeros(image_num_1.shape).astype(np.float32)
        if self.Miss_id == 1:
            image_num_1 = image_num_3 = image_num_4 = tmp
        if self.Miss_id == 2:
            image_num_2 = image_num_3 = image_num_4 = tmp
        if self.Miss_id == 3:
            image_num_1 = image_num_2 = image_num_4 = tmp
        if self.Miss_id == 4:
            image_num_1 = image_num_2 = image_num_3 = tmp
        if self.Miss_id == 5:
            image_num_3 = image_num_4 = tmp
        if self.Miss_id == 6:
            image_num_1 = image_num_3 = tmp
        if self.Miss_id == 7:
            image_num_1 = image_num_4 = tmp
        if self.Miss_id == 8:
            image_num_2 = image_num_3 = tmp
        if self.Miss_id == 9:
            image_num_2 = image_num_4 = tmp
        if self.Miss_id == 10:
            image_num_1 = image_num_2 = tmp
        if self.Miss_id == 11:
            image_num_3 = tmp
        if self.Miss_id == 12:
            image_num_4 = tmp
        if self.Miss_id == 13:
            image_num_1 = tmp
        if self.Miss_id == 14:
            image_num_2 = tmp

        image_num = np.concatenate([image_num_1, image_num_2, image_num_3, image_num_4])

        if self.random_label:
            label_random = 1
            # print(os.path.join(label_path, str(label_random)+".nii.gz"))
            label_image = sitk.ReadImage(os.path.join(label_path, "label.nii.gz"))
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

        return image_num, label_num.squeeze(0), query_num, self.filename_list[index]

    def __len__(self):
        return len(self.filename_list)

    def load_file_name_list(self, file_path):
        file_name_list = []
        with open(file_path, 'r') as file_to_read:
            while True:
                lines = file_to_read.readline().strip()  # 整行读取数据
                if not lines:
                    break
                file_name_list.append(lines.split('\n')[0])
        return file_name_list

if __name__ == "__main__":
    train_ds = Test_Dataset(r"C:\Users\HLX\Desktop\Additional Modelity\Seg\data\BraTS2023\test.txt",
                            64,
                            True)

    # 定义数据加载
    train_dl = DataLoader(train_ds, 1, False, num_workers=1)

    for i, (image, label, query,file_name) in enumerate(train_dl):
        print(i,image.size(),label.size(),query,file_name)
        break