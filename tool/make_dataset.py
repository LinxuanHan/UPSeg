import copy
import os
import shutil

import SimpleITK as sitk
import cv2
import numpy as np


def make_dataset(item_path,target_item_path):
    item_list = sorted(os.listdir(os.path.join(item_path,"data")))
    # print(os.path.join(item_path,item_list[1]))
    # print(os.path.join(target_item_path,"data", item_list[1]))
    shutil.copy(os.path.join(item_path,"data",item_list[0]),os.path.join(target_item_path,"data", item_list[0]))
    shutil.copy(os.path.join(item_path,"data",item_list[1]),os.path.join(target_item_path,"data", item_list[1]))
    shutil.copy(os.path.join(item_path,"data",item_list[2]),os.path.join(target_item_path,"data", item_list[2]))
    shutil.copy(os.path.join(item_path,"data",item_list[3]),os.path.join(target_item_path,"data", item_list[3]))

def make_all_label(item_path, target_item_path, label_name, label_id):
    item_list = sorted(os.listdir(item_path))
    label = sitk.ReadImage(os.path.join(item_path,item_list[0]))
    sitk.WriteImage(label, os.path.join(target_item_path,"seg", str(label_name)+".nii.gz"))

def make_label(item_path, target_item_path, label_name, label_id):
    item_list = sorted(os.listdir(os.path.join(item_path,"seg")))
    label = sitk.ReadImage(os.path.join(item_path,"seg",item_list[0]))
    label_num = sitk.GetArrayFromImage(label)
    label_target = np.zeros(label_num.shape)
    for i in label_id:
        label_tmp = copy.deepcopy(label_num)
        label_tmp[label_tmp != i] = 0
        label_tmp[label_tmp == i] = 1
        label_target += label_tmp
    label = sitk.GetImageFromArray(label_target)
    sitk.WriteImage(label, os.path.join(target_item_path,"seg", str(label_name)+".nii.gz"))

def make_canny(item_path, target_item_path, label_name, label_id):
    item_list = sorted(os.listdir(item_path))
    label = sitk.ReadImage(os.path.join(item_path,item_list[0]))
    label_num = sitk.GetArrayFromImage(label)
    label_target = np.zeros(label_num.shape)
    for i in label_id:
        label_tmp = copy.deepcopy(label_num)
        label_tmp[label_tmp != i] = 0
        label_tmp[label_tmp == i] = 1
        label_target += label_tmp
    for i in range(len(label_target)):
        label_target[i] = cv2.Canny(label_target[i].astype(np.uint8),threshold1=0,threshold2=2)
    label_target[label_target!=0]=1
    label = sitk.GetImageFromArray(label_target)
    sitk.WriteImage(label, os.path.join(target_item_path,"seg", str(label_name)+".nii.gz"))

if __name__ == "__main__":
    file_path = r"G:\BraTS2024-BraTS-GLI-TrainingData\crop"
    file_list = sorted(os.listdir(file_path))
    target_path = r"G:\BraTS2024-BraTS-GLI-TrainingData\crop_64_15"
    if not os.path.exists(target_path):
        os.makedirs(target_path)
    label_dict = [
        [1,[1]],
        [2,[2]],
        [3,[3]],
        [4,[4]],
        [5,[1,2]],
        [6,[1,3]],
        [7,[1,4]],
        [8,[2,3]],
        [9,[2,4]],
        [10,[3,4]],
        [11,[1,2,3]],
        [12,[1,2,4]],
        [13,[1,3,4]],
        [14,[2,3,4]],
        [15,[1,2,3,4]]
    ]
    # label_dict = [
    #     ["label",[1,2,3,4]],
    # ]
    # label_dict = [
    #     [1,[1]],
    #     [2,[2]],
    #     [3,[3]],
    #     [4,[1,2]],
    #     [5,[1,3]],
    #     [6,[2,3]],
    #     [7,[1,2,3]],
    # ]
    for i in range(len(file_list)):
        item_path = os.path.join(file_path,file_list[i])
        target_item_path = os.path.join(target_path,file_list[i])
        print(item_path)
        print(target_item_path)
        if not os.path.exists(target_item_path):
            os.makedirs(target_item_path)
            if not os.path.exists(os.path.join(target_item_path, "data")):
                os.makedirs(os.path.join(target_item_path, "data"))
            if not os.path.exists(os.path.join(target_item_path, "seg")):
                os.makedirs(os.path.join(target_item_path, "seg"))
        # make_dataset(item_path,target_item_path)
        # for k in range(len(label_dict)):
        #     make_all_label(item_path, target_item_path,label_dict[k][0],label_dict[k][1])
        # break
        for k in range(len(label_dict)):
            make_label(item_path, target_item_path,label_dict[k][0],label_dict[k][1])
            # make_canny(item_path, target_item_path,label_dict[k][0]+len(label_dict),label_dict[k][1])
        break