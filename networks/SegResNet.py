from monai.networks.nets import SegResNet
import torch

if __name__ == "__main__":
    device = torch.device('cuda:0')
    input = torch.ones([1, 2, 16, 16, 16]).to(device)
    model = SegResNet(
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            init_filters=16,
            in_channels=2,
            out_channels=2,
            dropout_prob=0.2,
        ).to(device)

    from thop import profile

    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")

    output = model(input)
    print(output.shape)