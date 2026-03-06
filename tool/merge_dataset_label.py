import copy
import os
import numpy as np
import SimpleITK as sitk
import pandas as pd
import csv
def ReadTXT(test_file):
    file_name_list = []
    with open(test_file, 'r') as file:
        while True:
            lines = file.readline().strip()  # 整行读取数据
            if not lines:
                break
            file_name_list.append(lines.split('\n')[0])
    file_name_list = sorted(file_name_list)

    return file_name_list

def Dice_cal(label_num,predt_num):
    dice_list = []

    ET_label = copy.deepcopy(label_num)
    ET_predt = copy.deepcopy(predt_num)
    ET_label[ET_label != 3] = 0
    ET_predt[ET_predt != 3] = 0
    ET_label[ET_label == 3] = 1
    ET_predt[ET_predt == 3] = 1
    intersection = np.sum(ET_label * ET_predt)
    denominator = np.sum(ET_label + ET_predt)
    dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(ET_label) == 0 and np.sum(ET_predt) == 0:
        dice = 1
    dice_list.append(dice)

    WT_label = copy.deepcopy(label_num)
    WT_predt = copy.deepcopy(predt_num)
    WT_label[WT_label != 0] = 1
    WT_predt[WT_predt != 0] = 1
    intersection = np.sum(WT_label * WT_predt)
    denominator = np.sum(WT_label + WT_predt)
    dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(WT_label) == 0 and np.sum(WT_predt) == 0:
        dice = 1
    dice_list.append(dice)

    TC_label = copy.deepcopy(label_num)
    TC_predt = copy.deepcopy(predt_num)
    TC_label[TC_label == 2] = 0
    TC_predt[TC_predt == 2] = 0
    TC_label[TC_label != 0] = 1
    TC_predt[TC_predt != 0] = 1
    intersection = np.sum(TC_label * TC_predt)
    denominator = np.sum(TC_label + TC_predt)
    dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(TC_label) == 0 and np.sum(TC_predt) == 0:
        dice = 1
    dice_list.append(dice)

    RC_label = copy.deepcopy(label_num)
    RC_predt = copy.deepcopy(predt_num)
    RC_label[RC_label != 4] = 0
    RC_predt[RC_predt != 4] = 0
    RC_label[RC_label == 4] = 1
    RC_predt[RC_predt == 4] = 1
    intersection = np.sum(RC_label * RC_predt)
    denominator = np.sum(RC_label + RC_predt)
    dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(RC_label) == 0 and np.sum(RC_predt) == 0:
        dice = 1
    dice_list.append(dice)

    return dice_list

if __name__ == "__main__":
    filepath = r"J:\AdditionModality\data\BraTS2023\Data_Multi_Label"
    target_path = r"J:\AdditionModality\data\BraTS2023\result_label"
    path_list = sorted(os.listdir(filepath))
    for j in range(len(path_list)):
        path = os.path.join(filepath, path_list[j], "label")
    
        label_1_path = os.path.join(path,"1.nii")
        label_2_path = os.path.join(path,"2.nii")
        label_3_path = os.path.join(path,"3.nii")
        target_item = os.path.join(path,"multi.nii.gz")

        image_1_num = sitk.GetArrayFromImage(sitk.ReadImage(label_1_path))
        image_2_num = sitk.GetArrayFromImage(sitk.ReadImage(label_2_path))
        image_3_num = sitk.GetArrayFromImage(sitk.ReadImage(label_3_path))

        image_1_num[image_1_num!=0] = 1
        image_2_num[image_2_num!=0] = 2
        image_3_num[image_3_num!=0] = 3
        target_num = np.zeros(image_1_num.shape)
        target_num[image_2_num!=0] = 2
        target_num[image_1_num!=0] = 1
        target_num[image_3_num!=0] = 3
        target_image = sitk.GetImageFromArray(target_num)
        sitk.WriteImage(target_image,target_item)
