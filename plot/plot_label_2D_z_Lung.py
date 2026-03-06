import SimpleITK as sitk
import numpy as np
import os
import cv2
def plot_label(image_path, target_path, slice, target_x, target_y):
    # slice = 1
    # target_x = 192
    # target_y = 192
    #
    # image_path = file_path
    # target_path = target_path

    tmp_1 = np.zeros((target_y, target_x))
    tmp_2 = np.zeros((target_y, target_x))
    tmp_3 = np.zeros((target_y, target_x))
    tmp = np.zeros((target_y, target_x, 3))

    image = sitk.ReadImage(image_path)
    image_num = sitk.GetArrayFromImage(image)
    (y, x) = image_num[slice].shape
    start_x = (target_x - x) // 2
    start_y = (target_y - y) // 2
    tmp_2[start_y:start_y + y, start_x:start_x + x] = image_num[slice]
    tmp_2[tmp_2 == 1] = 0
    tmp_2[tmp_2 == 2] = 188
    tmp_2[tmp_2 == 3] = 188

    tmp_3[start_y:start_y + y, start_x:start_x + x] = image_num[slice]
    tmp_3[tmp_3 == 1] = 188
    tmp_3[tmp_3 == 2] = 0
    tmp_3[tmp_3 == 3] = 188

    tmp[:, :, 0] = tmp_1
    tmp[:, :, 1] = tmp_2
    tmp[:, :, 2] = tmp_3
    # tmp = np.flipud(tmp)
    cv2.imwrite(target_path, tmp)


if __name__ == '__main__':
    # file_path = r"C:\Users\HLX\Desktop\Addition Modality fuwuqi\ECPC_IDS\076"
    # item = r"label"
    # miss_id = r"label.nii.gz"
    # file_path = os.path.join(file_path, item, miss_id)
    # target = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\ECPC\76\z"
    # name = r"076_label_z_1.png"

    file_path = r"C:\Users\HLX\Desktop\Addition Modality fuwuqi\Seg_Lung\result"
    file_list = os.listdir(file_path)
    target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\Lung\61"
    slice = 50
    target_x = 96
    target_y = 96
    miss_id = "3"
    for file in file_list:
        name = file.split("_")[0]
        result_path = os.path.join(file_path, file, miss_id)
        result_list = os.listdir(result_path)
        result = os.path.join(result_path, result_list[0])
        target_name = "076_"+name+"_z_"+miss_id+"_"+str(slice)+".png"
        target = os.path.join(target_path, target_name)
        print(result)
        plot_label(result, target, slice, target_x, target_y)

