import random
import shutil

import SimpleITK as sitk
import numpy
import os

if __name__ == "__main__":
    random.seed(20000701)
    main_modality = 0
    missing_rate = 0.01 #
    file_path = r"E:\HLX\Data\Upload_Data\BraTS2023\single_label_data_crop_64"
    file_list = sorted(os.listdir(file_path))
    target_path = r"E:\HLX\Data\Upload_Data\BraTS2023\missing_single_label_data_crop_64"
    if not os.path.exists(target_path):
        os.mkdir(target_path)
    for i in range(len(file_list)):
        item_path = os.path.join(file_path, file_list[i])
        item_image_path = os.path.join(item_path, "image")
        item_label_path = os.path.join(item_path, "label")

        item_target_path = os.path.join(target_path, file_list[i])
        if not os.path.exists(item_target_path):
            os.mkdir(item_target_path)
            os.mkdir(os.path.join(item_target_path,"image"))
            os.mkdir(os.path.join(item_target_path,"label"))

        # label copy
        shutil.copy(
            os.path.join(item_label_path, "label.nii.gz"),
            os.path.join(item_target_path, "label", "label.nii.gz"),
        )

        item_list = sorted(os.listdir(item_image_path))

        for j in range(len(item_list)):
            source_path = os.path.join(item_image_path,item_list[j])
            target_item = os.path.join(item_target_path,"image",item_list[j])
            if j == main_modality:
                shutil.copy(
                    source_path,
                    target_item
                )
                continue
            else:
                random_num = random.random()
                # print(random_num)
                if random_num > missing_rate:
                    image = sitk.ReadImage(source_path)
                    image_num = sitk.GetArrayFromImage(image) * 0
                    image = sitk.GetImageFromArray(image_num)
                    sitk.WriteImage(image,target_item)
                else:
                    shutil.copy(
                        source_path,
                        target_item
                    )
        # break
