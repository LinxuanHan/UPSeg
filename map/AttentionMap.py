import torch
import matplotlib.pyplot as plt
import numpy as np
from networks.CrossSeg3D_SwinVit_NPEmbedding import CrossSeg3D,Attention
import os
import SimpleITK as sitk
from dataset.dataset_train import Train_Dataset
import config
from tqdm import tqdm
from monai.data import DataLoader, decollate_batch

def input_data(file_path):
    image_path = file_path
    image_list = os.listdir(image_path)
    image_1 = sitk.ReadImage(os.path.join(image_path, image_list[0]))
    image_num_1 = np.expand_dims(sitk.GetArrayFromImage(image_1), axis=0)
    image_num_1 = image_num_1.astype(np.float32) / np.max(image_num_1)
    image_2 = sitk.ReadImage(os.path.join(image_path, image_list[1]))
    image_num_2 = np.expand_dims(sitk.GetArrayFromImage(image_2), axis=0)
    image_num_2 = image_num_2.astype(np.float32) / np.max(image_num_2)
    image_3 = sitk.ReadImage(os.path.join(image_path, image_list[2]))
    image_num_3 = np.expand_dims(sitk.GetArrayFromImage(image_3), axis=0)
    image_num_3 = image_num_3.astype(np.float32) / np.max(image_num_3)
    image_4 = sitk.ReadImage(os.path.join(image_path, image_list[3]))
    image_num_4 = np.expand_dims(sitk.GetArrayFromImage(image_4), axis=0)
    image_num_4 = image_num_4.astype(np.float32) / np.max(image_num_4)

    image_num = np.concatenate([image_num_1, image_num_2, image_num_3, image_num_4])
    return image_num

list_layer_1_1 = 0
list_layer_1_2 = 0
list_layer_1_3 = 0
list_layer_1_4 = 0
list_layer_2_1 = 0
list_layer_2_2 = 0
list_layer_2_3 = 0
list_layer_2_4 = 0
list_layer_3_1 = 0
list_layer_3_2 = 0
list_layer_3_3 = 0
list_layer_3_4 = 0
list_layer_4_1 = 0
list_layer_4_2 = 0
list_layer_4_3 = 0
list_layer_4_4 = 0
total = 0

# 示例输入
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CrossSeg3D(feature_channel=32,num_layers=4).to(device)
    args = config.args
    ckpt = torch.load(
        r'C:\Users\HLX\Desktop\Addition Modality\Seg\experiments\NP_SwinViT_32_4\latest_metric_model.pth')
    model.load_state_dict(ckpt)
    file_path =r"C:\Users\HLX\Desktop\crop_128"
    file_list = os.listdir(file_path)
    for image_id in range(1):
        total+=1
        image = os.path.join(file_path, file_list[image_id])
        input_tensor = input_data(image)
        input_tensor = torch.from_numpy(input_tensor).unsqueeze(0)
        # plt.imshow(input_tensor[0,0,64], cmap='viridis')
        # plt.title(f'T1c')
        # plt.colorbar()
        # plt.show()

        # valid_ds = Train_Dataset(args.valid_path, args.crop_size,True)
        # val_loader = DataLoader(dataset=valid_ds,batch_size=1,shuffle=False)
        input_tensor = input_tensor.to(device)
        seg_query = torch.tensor([[2]]).to(device)
        model.eval()
        #
        attention_scores = []


        def save_attention_hook(module, input, output):
            # output 是一个 tuple: (attention_output, weights)
            weights = output[1].detach().cpu()
            attention_scores.append(weights)


        for name, module in model.named_modules():
            if isinstance(module, Attention):
                module.register_forward_hook(save_attention_hook)

        # 推理并提取 attention
        with torch.no_grad():
            _ = model(input_tensor, seg_query)

        A,B,C,D = attention_scores[0].shape
        print(attention_scores[0].shape)
        list_layer_1_1 += torch.sum(attention_scores[0][:, :, :, 0]) / (A * B)
        list_layer_1_2 += torch.sum(attention_scores[0][:, :, :, 1]) / (A * B)
        list_layer_1_3 += torch.sum(attention_scores[0][:, :, :, 2]) / (A * B)
        list_layer_1_4 += torch.sum(attention_scores[0][:, :, :, 3]) / (A * B)

        A,B,C,D = attention_scores[1].shape
        list_layer_2_1 += torch.sum(attention_scores[1][:, :, :, 0]) / (A * B)
        list_layer_2_2 += torch.sum(attention_scores[1][:, :, :, 1]) / (A * B)
        list_layer_2_3 += torch.sum(attention_scores[1][:, :, :, 2]) / (A * B)
        list_layer_2_4 += torch.sum(attention_scores[1][:, :, :, 3]) / (A * B)

        A, B, C, D = attention_scores[2].shape
        list_layer_3_1 += torch.sum(attention_scores[2][:, :, :, 0]) / (A * B)
        list_layer_3_2 += torch.sum(attention_scores[2][:, :, :, 1]) / (A * B)
        list_layer_3_3 += torch.sum(attention_scores[2][:, :, :, 2]) / (A * B)
        list_layer_3_4 += torch.sum(attention_scores[2][:, :, :, 3]) / (A * B)

        A, B, C, D = attention_scores[3].shape
        list_layer_4_1 += torch.sum(attention_scores[3][:, :, :, 0]) / (A * B)
        list_layer_4_2 += torch.sum(attention_scores[3][:, :, :, 1]) / (A * B)
        list_layer_4_3 += torch.sum(attention_scores[3][:, :, :, 2]) / (A * B)
        list_layer_4_4 += torch.sum(attention_scores[3][:, :, :, 3]) / (A * B)

        print(list_layer_1_1 / total, list_layer_1_2 / total, list_layer_1_3 / total, list_layer_1_4 / total)
        print(list_layer_2_1 / total, list_layer_2_2 / total, list_layer_2_3 / total, list_layer_2_4 / total)
        print(list_layer_3_1 / total, list_layer_3_2 / total, list_layer_3_3 / total, list_layer_3_4 / total)
        print(list_layer_4_1 / total, list_layer_4_2 / total, list_layer_4_3 / total, list_layer_4_4 / total)

    #
    # for index, batch_data in tqdm(enumerate(val_loader), total=len(val_loader)):
    #     inputs, labels, querys = (
    #         batch_data[0].to(device),
    #         batch_data[1].to(device),
    #         batch_data[2].to(device),
    #     )
    #     print(inputs.shape)
    #     def save_attention_hook(module, input, output):
    #         # output 是一个 tuple: (attention_output, weights)
    #         weights = output[1].detach().cpu()
    #         attention_scores.append(weights)
    #
    #
    #     for name, module in model.named_modules():
    #         if isinstance(module, Attention):
    #             module.register_forward_hook(save_attention_hook)
    #
    #     # 推理并提取 attention
    #     with torch.no_grad():
    #         _ = model(inputs, seg_query)
    #
    #     A,B,C,D = attention_scores[0].shape
    #     list_layer_1_1 += torch.sum(attention_scores[0][:, :, :, 0]) / (A * B)
    #     list_layer_1_2 += torch.sum(attention_scores[0][:, :, :, 1]) / (A * B)
    #     list_layer_1_3 += torch.sum(attention_scores[0][:, :, :, 2]) / (A * B)
    #     list_layer_1_4 += torch.sum(attention_scores[0][:, :, :, 3]) / (A * B)
    #
    #     A,B,C,D = attention_scores[1].shape
    #     list_layer_2_1 += torch.sum(attention_scores[1][:, :, :, 0]) / (A * B)
    #     list_layer_2_2 += torch.sum(attention_scores[1][:, :, :, 1]) / (A * B)
    #     list_layer_2_3 += torch.sum(attention_scores[1][:, :, :, 2]) / (A * B)
    #     list_layer_2_4 += torch.sum(attention_scores[1][:, :, :, 3]) / (A * B)
    #
    #     A, B, C, D = attention_scores[2].shape
    #     list_layer_3_1 += torch.sum(attention_scores[2][:, :, :, 0]) / (A * B)
    #     list_layer_3_2 += torch.sum(attention_scores[2][:, :, :, 1]) / (A * B)
    #     list_layer_3_3 += torch.sum(attention_scores[2][:, :, :, 2]) / (A * B)
    #     list_layer_3_4 += torch.sum(attention_scores[2][:, :, :, 3]) / (A * B)
    #
    #     A, B, C, D = attention_scores[3].shape
    #     list_layer_4_1 += torch.sum(attention_scores[3][:, :, :, 0]) / (A * B)
    #     list_layer_4_2 += torch.sum(attention_scores[3][:, :, :, 1]) / (A * B)
    #     list_layer_4_3 += torch.sum(attention_scores[3][:, :, :, 2]) / (A * B)
    #     list_layer_4_4 += torch.sum(attention_scores[3][:, :, :, 3]) / (A * B)
    #
    #     print(list_layer_1_1 / total, list_layer_1_2 / total, list_layer_1_3 / total, list_layer_1_4 / total)
    #     print(list_layer_2_1 / total, list_layer_2_2 / total, list_layer_2_3 / total, list_layer_2_4 / total)
    #     print(list_layer_3_1 / total, list_layer_3_2 / total, list_layer_3_3 / total, list_layer_3_4 / total)
    #     print(list_layer_4_1 / total, list_layer_4_2 / total, list_layer_4_3 / total, list_layer_4_4 / total)
    #
