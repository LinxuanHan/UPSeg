import cv2
import os
import numpy as np
def Cal_label(label):
    tmp_1 = np.zeros((label.shape[0],label.shape[1]))
    label_1 = label[:, :]
    tmp_1[label_1 > 0] = 1
    return tmp_1

def DSC(label,mask):
    label_1 = Cal_label(label)
    mask_1 = Cal_label(mask)

    intersection = np.sum(label_1 * mask_1)
    denominator = np.sum(label_1 + mask_1)
    ET_dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(label_1) == 0 and np.sum(mask_1) == 0:
        ET_dice = 1


    dice = (round(ET_dice*100,2))
    print(dice)
    return dice

if __name__ == '__main__':
    file_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\Lung\61"
    target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\Lung\61"
    label_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\Lung\61\label.png"
    label_num = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    file_list = os.listdir(file_path)
    for image_item in file_list:
        # image_item = "1463_t2f_z_72_max_580.png"
        print(image_item)
        image_path = os.path.join(file_path, image_item)
        if os.path.isdir(image_path):
            dice_list = []
            model_list= os.listdir(image_path)
            for item in model_list:
                print(item)
                target = os.path.join(target_path, image_item,item)
                item_path = os.path.join(image_path, item)
                image = cv2.imread(item_path, cv2.IMREAD_GRAYSCALE)
                dice_list.append(DSC(label_num,image))
            print("avg:",round(np.average(dice_list),2))

        else:
            dice_list = []
            target = os.path.join(target_path, image_item)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            dice_list.append(DSC(label_num,image))
            print(np.average(dice_list))


