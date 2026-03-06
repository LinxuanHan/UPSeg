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
    path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\Missing Modality CrossSeg\15"
    
    label_1_path = os.path.join(path,"1")
    label_2_path = os.path.join(path,"2")
    label_3_path = os.path.join(path,"3")
    # label_4_path = os.path.join(path,"4")
    target_path = os.path.join(path,"result")
    if not os.path.exists(target_path):
        os.makedirs(target_path)

    result_1_list = sorted(os.listdir(label_1_path))
    result_2_list = sorted(os.listdir(label_2_path))
    result_3_list = sorted(os.listdir(label_3_path))
    # result_4_list = sorted(os.listdir(label_4_path))
    for i in range(len(result_1_list)):
        id = result_1_list[i].split('_')[0]
        image_1_path = os.path.join(os.path.join(label_1_path,result_1_list[i]))
        image_2_path = os.path.join(os.path.join(label_2_path,result_2_list[i]))
        image_3_path = os.path.join(os.path.join(label_3_path,result_3_list[i]))
        # image_4_path = os.path.join(os.path.join(label_4_path,result_1_list[i]))
        target_item = os.path.join(target_path,id+".nii.gz")
        print(image_2_path)
        image_1_num = sitk.GetArrayFromImage(sitk.ReadImage(image_1_path))
        image_2_num = sitk.GetArrayFromImage(sitk.ReadImage(image_2_path))
        image_3_num = sitk.GetArrayFromImage(sitk.ReadImage(image_3_path))
        # image_4_num = sitk.GetArrayFromImage(sitk.ReadImage(image_4_path))

        image_1_num[image_1_num!=0] = 1
        image_2_num[image_2_num!=0] = 2
        image_3_num[image_3_num!=0] = 3
        # image_4_num[image_4_num!=0] = 4

        target_num = np.zeros(image_1_num.shape)
        target_num[image_2_num!=0] = 2
        target_num[image_1_num!=0] = 1
        target_num[image_3_num!=0] = 3
        target_image = sitk.GetImageFromArray(target_num)
        sitk.WriteImage(target_image,target_item)
