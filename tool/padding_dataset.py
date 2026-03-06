import os
import numpy as np
import SimpleITK as sitk

if __name__ == "__main__":
    file_path = r"/AdditionModality/data/ISLES_Align_96"
    target_path = r"/AdditionModality/data/ISLES_Align_128_4"
    if not os.path.exists(target_path):
        os.makedirs(target_path)
    file_id_list = os.listdir(file_path)
    for i in range(len(file_id_list)):
        file_id = file_id_list[i]
        file_id_path = os.path.join(file_path, file_id)
        target_id_path = os.path.join(target_path, file_id)
        if not os.path.exists(target_id_path):
            os.makedirs(target_id_path)
        file_id_image_path = os.path.join(file_id_path, "image")
        file_id_label_path = os.path.join(file_id_path, "label")
        target_id_image_path = os.path.join(target_id_path, "image")
        target_id_label_path = os.path.join(target_id_path, "label")
        if not os.path.exists(target_id_image_path):
            os.makedirs(target_id_image_path)
        if not os.path.exists(target_id_label_path):
            os.makedirs(target_id_label_path)
        target_id_image_list = os.listdir(file_id_image_path)
        for i in range(len(target_id_image_list)):
            file_modality = os.path.join(file_id_image_path, target_id_image_list[i])
            target_modality = os.path.join(target_id_image_path, target_id_image_list[i])
            modality = sitk.ReadImage(file_modality)
            modality_num = sitk.GetArrayFromImage(modality)
            tmp = np.zeros((128,128,128))
            tmp[16:112,16:112,16:112] = modality_num
            modality = sitk.GetImageFromArray(tmp)
            sitk.WriteImage(modality, target_modality)
        tmp = np.zeros((128, 128, 128))
        modality = sitk.GetImageFromArray(tmp)
        sitk.WriteImage(modality, os.path.join(target_id_image_path, "z1.nii.gz"))

        label_path = os.path.join(file_id_label_path,"label.nii.gz")
        target_label = os.path.join(target_id_label_path, "label.nii.gz")
        modality = sitk.ReadImage(label_path)
        modality_num = sitk.GetArrayFromImage(modality)
        tmp = np.zeros((128, 128, 128))
        tmp[16:112, 16:112, 16:112] = modality_num
        modality = sitk.GetImageFromArray(tmp)
        sitk.WriteImage(modality, target_label)


    # file_image_list = os.path.join(file_path, "image")
    # file_label_list = os.path.join(file_path, "label")
    # target_image_list = os.path.join(target_path, "image")
    # target_label_list = os.path.join(target_path, "label")
    # if not os.path.exists(target_image_list):
    #     os.makedirs(target_image_list)
    # if not os.path.exists(target_label_list):
    #     os.makedirs(target_label_list)
    # id_list = os.listdir(file_image_list)
    #
    # for i in range(len(id_list)):
    #     print()