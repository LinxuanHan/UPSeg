import cv2
import os
import numpy as np
def Cal_label(label):
    tmp_1 = np.zeros((label.shape[0],label.shape[1]))
    tmp_2 = np.zeros_like(tmp_1)
    tmp_3 = np.zeros_like(tmp_1)
    label_2 = label[:, :, 1]
    label_3 = label[:, :, 2]

    tmp_1[label_2 > 0] = 1
    tmp_3[label_3 > 0] = 1
    tmp_3[label_2 < 188] = 0
    ET = tmp_3

    tmp_2[label_3 > 0] = 1
    tmp_1[tmp_2 > 0] = 1
    WT = tmp_1

    tmp_2[tmp_2 < 0] = 1
    TC = tmp_2
    return ET,TC,WT

def DSC(label,mask):
    label_1,label_2,label_3 = Cal_label(label)
    mask_1,mask_2,mask_3 = Cal_label(mask)

    intersection = np.sum(label_1 * mask_1)
    denominator = np.sum(label_1 + mask_1)
    ET_dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(label_1) == 0 and np.sum(mask_1) == 0:
        ET_dice = 1
    # print("ET:",ET_dice)

    intersection = np.sum(label_2 * mask_2)
    denominator = np.sum(label_2 + mask_2)
    TC_dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(label_2) == 0 and np.sum(mask_2) == 0:
        TC_dice = 1
    # print("TC:", TC_dice)

    intersection = np.sum(label_3 * mask_3)
    denominator = np.sum(label_3 + mask_3)
    WT_dice = (2.0 * intersection) / (denominator + 1e-7)
    if np.sum(label_3) == 0 and np.sum(mask_3) == 0:
        WT_dice = 1
    # print("WT:", WT_dice)

    dice = (round((ET_dice+TC_dice+WT_dice)/3*100,2))
    print(dice)
    return dice

if __name__ == '__main__':
    file_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\ISLES\52\z\96"
    target_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\ISLES\52\z\96"
    label_path = r"C:\Users\HLX\Desktop\Addition Modality\Seg\plot\label\ISLES\52\z\96\052_label_z_16.png"
    label_num = cv2.imread(label_path)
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
                image = cv2.imread(item_path)
                dice_list.append(DSC(label_num,image))
            print("avg:",round(np.average(dice_list),2))

        else:
            dice_list = []
            target = os.path.join(target_path, image_item)
            image = cv2.imread(image_path, -1)
            dice_list.append(DSC(label_num,image))
            print(np.average(dice_list))


