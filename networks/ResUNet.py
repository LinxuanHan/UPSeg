"""
This code is referenced from https://github.com/assassint2017/MICCAI-LITS2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ResUNet(nn.Module):
    def __init__(self, in_channel=1, out_channel=2 ,training=True):
        super().__init__()

        self.training = training
        self.dorp_rate = 0.2


        self.encoder_stage1 = nn.Sequential(
            nn.Conv3d(in_channel, 16, 3, 1, padding=1),
            nn.ReLU(16),

            nn.Conv3d(16, 16, 3, 1, padding=1),
            nn.ReLU(16),
        )

        self.encoder_stage2 = nn.Sequential(
            nn.Conv3d(32, 32, 3, 1, padding=1),
            nn.ReLU(32),

            nn.Conv3d(32, 32, 3, 1, padding=1),
            nn.ReLU(32),

            nn.Conv3d(32, 32, 3, 1, padding=1),
            nn.ReLU(32),
        )

        self.encoder_stage3 = nn.Sequential(
            nn.Conv3d(64, 64, 3, 1, padding=1),
            nn.ReLU(64),

            nn.Conv3d(64, 64, 3, 1, padding=2, dilation=2),
            nn.ReLU(64),

            nn.Conv3d(64, 64, 3, 1, padding=4, dilation=4),
            nn.ReLU(64),
        )

        self.encoder_stage4 = nn.Sequential(
            nn.Conv3d(128, 128, 3, 1, padding=3, dilation=3),
            nn.ReLU(128),

            nn.Conv3d(128, 128, 3, 1, padding=4, dilation=4),
            nn.ReLU(128),

            nn.Conv3d(128, 128, 3, 1, padding=5, dilation=5),
            nn.ReLU(128),
        )

        self.decoder_stage1 = nn.Sequential(
            nn.Conv3d(128, 256, 3, 1, padding=1),
            nn.ReLU(256),

            nn.Conv3d(256, 256, 3, 1, padding=1),
            nn.ReLU(256),

            nn.Conv3d(256, 256, 3, 1, padding=1),
            nn.ReLU(256),
        )

        self.decoder_stage2 = nn.Sequential(
            nn.Conv3d(128 + 64, 128, 3, 1, padding=1),
            nn.ReLU(128),

            nn.Conv3d(128, 128, 3, 1, padding=1),
            nn.ReLU(128),

            nn.Conv3d(128, 128, 3, 1, padding=1),
            nn.ReLU(128),
        )

        self.decoder_stage3 = nn.Sequential(
            nn.Conv3d(64 + 32, 64, 3, 1, padding=1),
            nn.ReLU(64),

            nn.Conv3d(64, 64, 3, 1, padding=1),
            nn.ReLU(64),

            nn.Conv3d(64, 64, 3, 1, padding=1),
            nn.ReLU(64),
        )

        self.decoder_stage4 = nn.Sequential(
            nn.Conv3d(32 + 16, 32, 3, 1, padding=1),
            nn.ReLU(32),

            nn.Conv3d(32, 32, 3, 1, padding=1),
            nn.ReLU(32),
        )

        self.down_conv1 = nn.Sequential(
            nn.Conv3d(16, 32, 2, 2),
            nn.ReLU(32)
        )

        self.down_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, 2, 2),
            nn.ReLU(64)
        )

        self.down_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, 2, 2),
            nn.ReLU(128)
        )

        self.down_conv4 = nn.Sequential(
            nn.Conv3d(128, 256, 3, 1, padding=1),
            nn.ReLU(256)
        )

        self.up_conv2 = nn.Sequential(
            nn.ConvTranspose3d(256, 128, 2, 2),
            nn.ReLU(128)
        )

        self.up_conv3 = nn.Sequential(
            nn.ConvTranspose3d(128, 64, 2, 2),
            nn.ReLU(64)
        )

        self.up_conv4 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, 2, 2),
            nn.ReLU(32)
        )

        self.map4 = nn.Sequential(
            nn.Conv3d(32, out_channel, 1, 1),
        )

    def forward(self, inputs):

        long_range1 = self.encoder_stage1(inputs) #+ inputs
        short_range1 = self.down_conv1(long_range1)

        long_range2 = self.encoder_stage2(short_range1)
        long_range2 = F.dropout(long_range2, self.dorp_rate, self.training)

        short_range2 = self.down_conv2(long_range2)

        long_range3 = self.encoder_stage3(short_range2)
        long_range3 = F.dropout(long_range3, self.dorp_rate, self.training)

        short_range3 = self.down_conv3(long_range3)

        long_range4 = self.encoder_stage4(short_range3)
        long_range4 = F.dropout(long_range4, self.dorp_rate, self.training)

        outputs = self.decoder_stage1(long_range4)
        outputs = F.dropout(outputs, self.dorp_rate, self.training)

        short_range6 = self.up_conv2(outputs)

        outputs = self.decoder_stage2(torch.cat([short_range6, long_range3], dim=1))
        outputs = F.dropout(outputs, self.dorp_rate, self.training)

        short_range7 = self.up_conv3(outputs)

        outputs = self.decoder_stage3(torch.cat([short_range7, long_range2], dim=1))
        outputs = F.dropout(outputs, self.dorp_rate, self.training)

        short_range8 = self.up_conv4(outputs)

        outputs = self.decoder_stage4(torch.cat([short_range8, long_range1], dim=1))

        output4 = self.map4(outputs)

        return output4

if __name__ == "__main__":
    import config
    args = config.args
    device = torch.device('cpu')
    model = ResUNet(in_channel=4, out_channel=4,training=True).to(device)
    input = torch.ones([1,4,16,16,16]).to(device)

    from thop import profile
    flops, params = profile(model, inputs=(input,))
    print(f"FLOPs: {flops}")
    print(f"Params: {params}")

    num_params = 0
    for param in model.up_conv2.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)

    num_params = 0
    for param in model.up_conv3.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)

    num_params = 0
    for param in model.up_conv4.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)

    output = model(input)
    print(output.shape)