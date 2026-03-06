import torch
import matplotlib.pyplot as plt
import numpy as np
from networks.CrossSeg3D_SwinVit_NPEmbedding import CrossSeg3D,Attention
import os
import SimpleITK as sitk
def extract_attention_maps(model, input_tensor, seg_query):
    model.eval()
    attention_maps = []

    # 替换 decoder 的 Block 中 forward 方法以返回所有 weights
    hooks = []

    def get_attention_hook(layer_idx):
        def hook_fn(module, input, output):
            _, weights = output
            attention_maps.append(weights.detach().cpu())
        return hook_fn

    for i, layer in enumerate(model.decoder.layer):
        hook = layer.attn.register_forward_hook(get_attention_hook(i))
        hooks.append(hook)

    # Forward pass
    with torch.no_grad():
        _ = model(input_tensor, seg_query)

    # 清理 hook
    for h in hooks:
        h.remove()

    return attention_maps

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
    # image_4 = sitk.ReadImage(os.path.join(image_path, image_list[3]))
    # image_num_4 = np.expand_dims(sitk.GetArrayFromImage(image_4), axis=0)
    # image_num_4 = image_num_4.astype(np.float32) / np.max(image_num_4)

    image_num = np.concatenate([image_num_1, image_num_2, image_num_3])
    return image_num
# 示例输入
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CrossSeg3D(feature_channel=32,num_layers=4).to(device)

    ckpt = torch.load(
        r'C:\Users\HLX\Desktop\Seg_ISLES\CrossSeg_ISLES_32_4_96_4_4000_0.0001_Softmax_4Cls_NoBackground\latest_metric_model.pth')
    model.load_state_dict(ckpt)
    file_path = r"C:\Users\HLX\Desktop\ISLES_Align_96"
    file_list = sorted(os.listdir(file_path))
    list_layer_1_1 = 0
    list_layer_1_2 = 0
    list_layer_1_3 = 0
    list_layer_2_1 = 0
    list_layer_2_2 = 0
    list_layer_2_3 = 0
    list_layer_3_1 = 0
    list_layer_3_2 = 0
    list_layer_3_3 = 0
    list_layer_4_1 = 0
    list_layer_4_2 = 0
    list_layer_4_3 = 0
    total = 0
    for file in file_list:
        total+=1
        print(file)
        image_path = os.path.join(file_path, file, "image")
        input_tensor = input_data(image_path)
        input_tensor = torch.from_numpy(input_tensor).unsqueeze(0)
        # plt.imshow(input_tensor[0,0,64], cmap='viridis')
        # plt.title(f'T1c')
        # plt.colorbar()
        # plt.show()

        input_tensor = input_tensor.to(device)
        seg_query = torch.tensor([[0]]).to(device)
        model.eval()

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

        # 创建保存目录
        # os.makedirs("attention_scores", exist_ok=True)

        # 保存 attention score 到文件
        A,B,C,D = attention_scores[0].shape
        # print(A,B,C,D)
        list_layer_1_1 += torch.sum(attention_scores[0][:, :, :, 0])/(A*B)
        # print(torch.sum(attention_scores[0][:, :, :, 0])/(A*B))
        list_layer_1_2 += torch.sum(attention_scores[0][:, :, :, 1]) / (A * B)
        # print(torch.sum(attention_scores[0][:, :, :, 1])/(A*B))
        list_layer_1_3 += torch.sum(attention_scores[0][:, :, :, 2]) / (A * B)
        # print(torch.sum(attention_scores[0][:, :, :, 2])/(A*B))
        # print(torch.sum(attention_scores[0][:, :, :, 3])/(A*B))
        # print("________________________________________")


        A,B,C,D = attention_scores[1].shape
        # print(A, B, C, D)
        list_layer_2_1 += torch.sum(attention_scores[1][:, :, :, 0]) / (A * B)
        # print(torch.sum(attention_scores[1][:, :, :, 0]) /(A*B))
        list_layer_2_2 += torch.sum(attention_scores[1][:, :, :, 1]) / (A * B)
        # print(torch.sum(attention_scores[1][:, :, :, 1]) /(A*B))
        list_layer_2_3 += torch.sum(attention_scores[1][:, :, :, 2]) / (A * B)
        # print(torch.sum(attention_scores[1][:, :, :, 2]) /(A*B))
        # print(torch.sum(attention_scores[1][:, :, :, 3]) /(A*B))
        # print("________________________________________")


        A, B, C, D = attention_scores[2].shape
        # print(A, B, C, D)
        list_layer_3_1 += torch.sum(attention_scores[2][:, :, :, 0]) / (A * B)
        # print(torch.sum(attention_scores[2][:, :, :, 0]) / (A * B))
        list_layer_3_2 += torch.sum(attention_scores[2][:, :, :, 1]) / (A * B)
        # print(torch.sum(attention_scores[2][:, :, :, 1]) / (A * B))
        list_layer_3_3 += torch.sum(attention_scores[2][:, :, :, 2]) / (A * B)
        # print(torch.sum(attention_scores[2][:, :, :, 2]) / (A * B))
        # print(torch.sum(attention_scores[2][:, :, :, 3]) / (A * B))
        # print("________________________________________")


        A, B, C, D = attention_scores[3].shape
        # print(A, B, C, D)
        list_layer_4_1 += torch.sum(attention_scores[3][:, :, :, 0]) / (A * B)
        # print(torch.sum(attention_scores[3][:, :, :, 0]) / (A * B))
        list_layer_4_2 += torch.sum(attention_scores[3][:, :, :, 1]) / (A * B)
        # print(torch.sum(attention_scores[3][:, :, :, 1]) / (A * B))
        list_layer_4_3 += torch.sum(attention_scores[3][:, :, :, 2]) / (A * B)
        # print(torch.sum(attention_scores[3][:, :, :, 2]) / (A * B))
        # print(torch.sum(attention_scores[3][:, :, :, 3]) / (A * B))

        print(list_layer_1_1/total, list_layer_1_2/total, list_layer_1_3/total)
        print(list_layer_2_1/total, list_layer_2_2/total, list_layer_2_3/total)
        print(list_layer_3_1/total, list_layer_3_2/total, list_layer_3_3/total)
        print(list_layer_4_1/total, list_layer_4_2/total, list_layer_4_3/total)
