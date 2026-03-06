import SimpleITK as sitk
import numpy as np
import os
import cv2

if __name__ == '__main__':
    file_path = r"F:\AdditionModality\data\BraTS2023\Data_Single_Label\BraTS-GLI-01463-000\image\BraTS-GLI-01463-000-t2f.nii.gz"
    target = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\image"
    name = r"1463_t2f_y_111_max_580.png"
    slice = 111
    target_x = 240
    target_y = 240
    min = 0
    max = 580

    image_path = file_path
    target_path = os.path.join(target, name)

    tmp = np.zeros((target_x,target_y))
    image = sitk.ReadImage(image_path)
    image_num = sitk.GetArrayFromImage(image)
    (y,x) = image_num[:,slice,:].shape
    start_x = (target_x-x)//2
    start_y = (target_y-y)//2
    tmp[start_y:start_y+y,start_x:start_x+x] = image_num[:,slice,:]
    tmp[tmp<min] = min
    tmp[tmp>max] = max
    tmp = tmp/np.max(tmp) *255

    cv2.imwrite(target_path, tmp)



