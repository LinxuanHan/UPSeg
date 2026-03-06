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
    for i in range(2):
        A = copy.deepcopy(label_num)
        B = copy.deepcopy(predt_num)
        A[A != (i + 1)] = 0
        B[B != (i + 1)] = 0
        A[A == (i + 1)] = 1
        B[B == (i + 1)] = 1
        intersection = np.sum(A * B)
        denominator = np.sum(A + B)
        dice = (2.0 * intersection) / (denominator + 1e-7)

        if np.sum(A)==0 and np.sum(B)==0:
            dice=1
        dice_list.append(dice)
    return dice_list

def HD95_cal(label_num,predt_num):
    HD_list = []
    for i in range(1):
        A = copy.deepcopy(label_num)
        B = copy.deepcopy(predt_num)
        A[A != (i + 1)] = 0
        B[B != (i + 1)] = 0
        A[A == (i + 1)] = 1
        B[B == (i + 1)] = 1
        try:
            hd95 = metric.binary.hd95(A, B)
        except:
            hd95 = 100
        HD_list.append(hd95)

    return HD_list

if __name__ == "__main__":
    test_file = r"C:\Users\HLX\Desktop\Addition Modality\Seg\data\ISLES\test.txt"
    result_path = r"C:\Users\HLX\Desktop\Addition Modality fuwuqi\Seg_ISLES\EffDec3D_BraTS2023_32_4_128_2_200_0.0001_Softmax_4Cls_NoBackground\15"
    target_path = r"C:\Users\HLX\Desktop\Addition Modality fuwuqi\Seg_ISLES\EffDec3D_BraTS2023_32_4_128_2_200_0.0001_Softmax_4Cls_NoBackground"

    file_name_list = ReadTXT(test_file)
    result_list = sorted(os.listdir(result_path))
    dice_result_list = []
    HD_result_list = []
    for i in range(len(file_name_list)):
        label_file_path = os.path.join(file_name_list[i],"label","label.nii.gz")
        predt_file_path = os.path.join(result_path,result_list[i])
        print(label_file_path)
        print(predt_file_path)
        label_image = sitk.ReadImage(label_file_path)
        predt_image = sitk.ReadImage(predt_file_path)
        label_num = sitk.GetArrayFromImage(label_image)
        predt_num = sitk.GetArrayFromImage(predt_image)
        dice_list = Dice_cal(label_num,predt_num)
        dice_result_list.append(dice_list)
        print(dice_list)

        HD_list = HD95_cal(label_num,predt_num)

        HD_result_list.append(HD_list)

    with open(os.path.join(target_path, "result.csv"), "w", newline='') as file:
        writer = csv.writer(file)
        for i in range(len(result_list)):
            writer.writerow([result_list[i], dice_result_list[i][0]])#, dice_result_list[i][1], dice_result_list[i][2], dice_result_list[i][3]])
        sum = 0
        for i in range(len(result_list)):
            sum += dice_result_list[i][0]
        print(sum/len(result_list),np.var(dice_result_list))

    with open(os.path.join(target_path, "brain_result_hd95.csv"), "w", newline='') as file:
        writer = csv.writer(file)
        sum1 = 0
        sum2 = 0
        sum3 = 0
        for i in range(len(HD_result_list)):
            sum1 += HD_result_list[i][0]
            writer.writerow([result_list[i], HD_result_list[i][0]])
        print(sum1,len(result_list))
        print(sum1/len(HD_result_list)*2)
        print(np.std(HD_result_list)*2)