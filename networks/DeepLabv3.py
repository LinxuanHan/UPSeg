from Deeplabv3.deeplavv3_mode import deeplabv3_resnet50
import torch

if __name__ == "__main__":
    import config
    args = config.args
    device = torch.device('cuda:0')
    model = deeplabv3_resnet50(aux=True,num_classes=5).to(device)
    input = torch.ones([2,4,64,64]).to(device)

    from thop import profile

    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")

    output = model(input)
    print(output["out"].shape)