import SimpleITK as sitk
import numpy as np
import os
import cv2

if __name__ == '__main__':
    file_path = r"F:\Data\lung_96\061\image\H.nii.gz"
    target = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\image\Lung\z"
    name = r"061_H_z_50_max_200.png"
    slice = 49
    target_x = 96
    target_y = 96
    min = 0
    max = 0.75

    image_path = file_path
    target_path = os.path.join(target, name)

    tmp = np.zeros((target_x,target_y))
    image = sitk.ReadImage(image_path)
    image_num = sitk.GetArrayFromImage(image)
    (y,x) = image_num[slice].shape
    start_x = (target_x-x)//2
    start_y = (target_y-y)//2
    tmp[start_y:start_y+y,start_x:start_x+x] = image_num[slice]
    tmp[tmp<min] = min
    tmp[tmp>max] = max
    print(max)
    tmp = (tmp-min)/(max)*255
    # tmp = np.abs(tmp-255)

    # tmp = np.flipud(tmp)
    cv2.imwrite(target_path, tmp)



