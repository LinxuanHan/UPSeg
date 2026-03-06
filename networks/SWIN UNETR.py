from monai.networks.nets import SwinUNETR
import torch

if __name__ == "__main__":
    device = torch.device('cpu')
    model = SwinUNETR(
        img_size=(16,16,16),
        in_channels=2,
        out_channels=2,
        feature_size=48,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=True,
    ).to(device)
    input = torch.ones([1,2,16,16,16]).to(device)

    from thop import profile

    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")

    output = model(input)
    print(output.shape)

