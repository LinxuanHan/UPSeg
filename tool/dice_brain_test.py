import copy
import os
import numpy as np
import SimpleITK as sitk
import pandas as pd
import csv
from medpy import metric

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
    return dice_list

def HD95_cal(label_num,predt_num):
    HD95_list = []

    ET_label = copy.deepcopy(label_num)
    ET_predt = copy.deepcopy(predt_num)
    ET_label[ET_label != 3] = 0
    ET_predt[ET_predt != 3] = 0
    ET_label[ET_label == 3] = 1
    ET_predt[ET_predt == 3] = 1
    try:
        hd95 = metric.binary.hd95(ET_label, ET_predt)
    except:
        hd95 = 128
    HD95_list.append(hd95)


    WT_label = copy.deepcopy(label_num)
    WT_predt = copy.deepcopy(predt_num)
    WT_label[WT_label != 0] = 1
    WT_predt[WT_predt != 0] = 1
    try:
        hd95 = metric.binary.hd95(WT_label, WT_predt)
    except:
        hd95 = 128
    HD95_list.append(hd95)

    TC_label = copy.deepcopy(label_num)
    TC_predt = copy.deepcopy(predt_num)
    TC_label[TC_label == 2] = 0
    TC_predt[TC_predt == 2] = 0
    TC_label[TC_label != 0] = 1
    TC_predt[TC_predt != 0] = 1
    try:
        hd95 = metric.binary.hd95(TC_label, TC_predt)
    except:
        hd95 = 128
    HD95_list.append(hd95)
    return HD95_list


def dice(tset_file,result_path,target_path):

    file_name_list = ReadTXT(test_file)
    result_list = sorted(os.listdir(result_path))
    dice_result_list = []
    HD_result_list = []
    for i in range(len(file_name_list)):
        label_file_path = os.path.join(file_name_list[i],"label","label.nii.gz")
        predt_file_path = os.path.join(result_path,result_list[i])
        # print(label_file_path)
        # print(predt_file_path)
        label_image = sitk.ReadImage(label_file_path)
        predt_image = sitk.ReadImage(predt_file_path)
        label_num = sitk.GetArrayFromImage(label_image)
        predt_num = sitk.GetArrayFromImage(predt_image)
        try:
            dice_list = Dice_cal(label_num,predt_num)
        except:
            continue
        dice_result_list.append(dice_list)

        # try:
        #     HD_list = HD95_cal(label_num,predt_num)
        # except:
        #     continue
        # HD_result_list.append(HD_list)

        # print(dice_list)

    with open(os.path.join(target_path, "brain_result.csv"), "w", newline='') as file:
        writer = csv.writer(file)
        sum1 = 0
        sum2 = 0
        sum3 = 0
        for i in range(len(dice_result_list)):
            sum1 += dice_result_list[i][0]
            sum2 += dice_result_list[i][1]
            sum3 += dice_result_list[i][2]
            writer.writerow([result_list[i], dice_result_list[i][0], dice_result_list[i][1], dice_result_list[i][2]])
        #print(sum1,sum2,sum3,len(result_list))
        print(round(sum1/len(dice_result_list)*100,2))
        print(round(sum2/len(dice_result_list)*100,2))
        print(round(sum3/len(dice_result_list)*100,2))

        #print(np.std(dice_result_list[:][0]),np.std(dice_result_list[:][1]),np.std(dice_result_list[:][2]))
        #print((sum1+sum2+sum3)/(len(result_list)*3))

    # with open(os.path.join(target_path, "brain_result_hd95.csv"), "w", newline='') as file:
    #     writer = csv.writer(file)
    #     sum1 = 0
    #     sum2 = 0
    #     sum3 = 0
    #     for i in range(len(HD_result_list)):
    #         sum1 += HD_result_list[i][0]
    #         sum2 += HD_result_list[i][1]
    #         sum3 += HD_result_list[i][2]
    #         writer.writerow([result_list[i], HD_result_list[i][0], HD_result_list[i][1], HD_result_list[i][2]])
    #     print(sum1,sum2,sum3,len(result_list))
    #     print(sum1/len(HD_result_list),sum2/len(HD_result_list),sum3/len(HD_result_list))
    #     print(np.std(HD_result_list[:][0]),np.std(HD_result_list[:][1]),np.std(HD_result_list[:][2]))

if __name__ == "__main__":
    for i in range(1,16):
        print(i)
        test_file = r"C:\Users\HLX\Desktop\Addition Modality\Seg\data\BraTS2023\test.txt"
        result_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\SlimUNETR_BraTS2023_32_4_128_4_200_0.0001_Softmax_4Cls_NoBackground"
        target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\SlimUNETR_BraTS2023_32_4_128_4_200_0.0001_Softmax_4Cls_NoBackground"
        result_path = os.path.join(result_path,str(i))
        target_path = os.path.join(target_path,str(i))
        if os.path.exists(os.path.join(target_path,"brain_result.csv")):
            os.remove(os.path.join(target_path,"brain_result.csv"))
        dice(test_file,result_path, target_path)