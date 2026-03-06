import cv2
import os
import numpy as np
if __name__ == '__main__':
    file_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\image\Lung\z"
    target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\image_crop\Lung\z"
    file_list = os.listdir(file_path)
    for image_item in file_list:
        print(image_item)
        # image_item = "1463_t2f_z_72_max_580.png"
        image_path = os.path.join(file_path, image_item)
        if os.path.isdir(image_path):
            model_list= os.listdir(image_path)
            for item in model_list:
                target = os.path.join(target_path, image_item,item)
                item_path = os.path.join(image_path, item)
                image = cv2.imread(item_path, -1)
                crop_image = image[6:76, 12:82]
                # crop_image = np.flipud(crop_image)
                cv2.imwrite(target, crop_image)
        else:
            target = os.path.join(target_path, image_item)
            image = cv2.imread(image_path, -1)
            print(image.shape)
            crop_image = image[6:76, 12:82]
            # crop_image = np.flipud(crop_image)
            print(crop_image.shape)
            cv2.imwrite(target, crop_image)
