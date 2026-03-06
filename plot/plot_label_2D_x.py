import SimpleITK as sitk
import numpy as np
import os
import cv2

if __name__ == '__main__':
    file_path = r"C:\Users\HLX\Desktop\Addition Modality fuwuqi\UHVED_BraTS2023_32_4_128_1_200_0.0001_Softmax_4Cls_NoBackground"
    file_path = os.path.join(file_path, r"2\BraTS-GLI-01463-000.nii.gz")
    target = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\1463\x\D2Net"
    name = r"1463_D2Net_miss_2_x_94.png"
    slice = 96
    target_x = 240
    target_y = 240

    image_path = file_path
    target_path = os.path.join(target, name)

    tmp_1 = np.zeros((target_y, target_x))
    tmp_2 = np.zeros((target_y, target_x))
    tmp_3 = np.zeros((target_y, target_x))
    tmp = np.zeros((target_y, target_x, 3))

    image = sitk.ReadImage(image_path)
    image_num = sitk.GetArrayFromImage(image)
    (y,x) = image_num[:,:,slice].shape
    start_x = (target_x-x)//2
    start_y = (target_y-y)//2
    tmp_2[start_y:start_y+y, start_x:start_x+x] = image_num[:,:,slice]
    tmp_2[tmp_2 == 1] = 0
    tmp_2[tmp_2 == 2] = 188
    tmp_2[tmp_2 == 3] = 188

    tmp_3[start_y:start_y + y, start_x:start_x + x] = image_num[:,:,slice]
    tmp_3[tmp_3 == 1] = 188
    tmp_3[tmp_3 == 2] = 0
    tmp_3[tmp_3 == 3] = 188

    tmp[:,:,0] = tmp_1
    tmp[:,:,1] = tmp_2
    tmp[:,:,2] = tmp_3
    cv2.imwrite(target_path, tmp)



