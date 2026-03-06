import SimpleITK as sitk
import os
import numpy as np

def transpose_crop(item_path,target_path,start_0,start_1,start_2,end_0,end_1,end_2):
    item_list = sorted(os.listdir(item_path))
    for i in range(len(item_list)):
        image_path = os.path.join(item_path, item_list[i])
        image = sitk.ReadImage(image_path)
        num = sitk.GetArrayFromImage(image)
        num = num[start_0:end_0, start_1:end_1, start_2:end_2]
        image = sitk.GetImageFromArray(num)
        print(os.path.join(target_path, item_list[i]))
        sitk.WriteImage(image, os.path.join(target_path, item_list[i]))

def calculate_start_end(file_path):
    file_list = os.listdir(file_path)
    item_path = os.path.join(file_path,file_list[0])
    item_image = sitk.ReadImage(item_path)
    item_num = sitk.GetArrayFromImage(item_image)
    for i in range(len(item_num)):
        if np.sum(item_num[i]) != 0:
            start_0 = i
            break
    for i in range(len(item_num)):
        if np.sum(item_num[-i]) != 0:
            end_0 = len(item_num)-i
            break

    for i in range(len(item_num[0])):
        if np.sum(item_num[:,i,:]) != 0:
            start_1 = i
            break
    for i in range(len(item_num)):
        if np.sum(item_num[:,-i,:]) != 0:
            end_1 = len(item_num[0])-i
            break

    for i in range(len(item_num[0][0])):
        if np.sum(item_num[:,:,i]) != 0:
            start_2 = i
            break
    for i in range(len(item_num[0][0])):
        if np.sum(item_num[:,:,-i]) != 0:
            end_2 = len(item_num[0][0])-i
            break

    return start_0,start_1,start_2,end_0,end_1,end_2

if __name__ == "__main__":
    # file_path = r"D:\BraTS2024-BraTS-GLI-TrainingData\training_data1_v2"
    file_path = r"D:\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    target_path = r"E:\HLX\Data\Upload_Data\BraTS2023\label_data_crop_64"

    file_list = os.listdir(file_path)
    for i in range(len(file_list)):
        start_0,start_1,start_2,end_0,end_1,end_2 = calculate_start_end(os.path.join(file_path, file_list[i]))
        # if end_0 - start_0 < 128:
        #     end_0 = start_0 + 128
        # if end_0 > 181:
        #     end_0 = 181
        #     start_0 = 181-128
        # if end_1 - start_1 < 66:
        #     end_1 = start_1 + 66
        # if end_1 > 218:
        #     end_1 = 218
        #     start_1 = 218-66
        # if end_2 - start_2 < 66:
        #     end_2 = start_2 + 66
        # if end_2 > 181:
        #     end_2 = 181
        #     start_2 = 181-66

        if end_0 - start_0 < 64:
            end_0 = start_0 + 64
        if end_0 > 155:
            end_0 = 155
            start_0 = 155-64
        if end_1 - start_1 < 64:
            end_1 = start_1 + 64
        if end_1 > 240:
            end_1 = 240
            start_1 = 240-64
        if end_2 - start_2 < 64:
            end_2 = start_2 + 64
        if end_2 > 240:
            end_2 = 240
            start_2 = 240-64
        print(end_0-start_0,end_1-start_1,end_2-start_2)

        item_path = os.path.join(file_path,file_list[i])
        item_target_path = os.path.join(target_path,file_list[i])
        transpose_crop(item_path,item_target_path,start_0,start_1,start_2,end_0,end_1,end_2)
        print(item_target_path)
        # break




