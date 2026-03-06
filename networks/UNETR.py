import torch
from monai.networks.nets import UNETR

if __name__ == "__main__":
    device = torch.device('cuda:0')
    model = UNETR(
        in_channels=2,
        out_channels=2,
        img_size=(16, 16, 16),
        feature_size=16,
        hidden_size=768,
        mlp_dim=3072,
        num_heads=12,
        norm_name="instance",
        res_block=True,
        dropout_rate=0.0,
    ).to(device)
    input = torch.ones([1,2,16,16,16]).to(device)

    from thop import profile
    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")

    output = model(input)
    print(output.shape)

