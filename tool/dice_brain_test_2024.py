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
    test_file = r"J:\AdditionModality\data\BraTS2024\Data_Single_Label"
    target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\nnFormer_BraTS2024_64_4_64_8_200_0.0001_Softmax_4Cls_NoBackground"
    result_path = os.path.join(target_path,"result")


    result_list = sorted(os.listdir(result_path))
    dice_result_list = []
    for i in range(len(result_list)):
        id = result_list[i].split('.')[0]
        print(id)
        test_file_id = os.path.join(test_file,id,"label","label.nii.gz")
        pre_file_id = os.path.join (result_path,id)
        print(test_file_id)
        test_image = sitk.ReadImage(test_file_id)
        test_image = sitk.GetArrayFromImage(test_image)
        print(test_image.shape)
        pre_image = sitk.ReadImage(pre_file_id)
        pre_image = sitk.GetArrayFromImage(pre_image)
        print(pre_image.shape)
        dice_list = Dice_cal(test_image, pre_image)
        dice_result_list.append(dice_list)
        print(dice_list)

    with open(os.path.join(target_path, "brain_result_new.csv"), "w", newline='') as file:
        writer = csv.writer(file)
        sum1 = 0
        sum2 = 0
        sum3 = 0
        sum4 = 0
        for i in range(len(result_list)):
            sum1 += dice_result_list[i][0]
            sum2 += dice_result_list[i][1]
            sum3 += dice_result_list[i][2]
            sum4 += dice_result_list[i][3]
            writer.writerow([result_list[i], dice_result_list[i][0], dice_result_list[i][1], dice_result_list[i][2], dice_result_list[i][3]])
        print(sum1/len(result_list),sum2/len(result_list),sum3/len(result_list),sum4/len(result_list))