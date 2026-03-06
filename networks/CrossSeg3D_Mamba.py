from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from monai.networks.nets.vit import ViT
from monai.utils import ensure_tuple_rep
from collections.abc import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
# from CrossAttention import Block
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm


import copy
import logging
import math

from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrPrUpBlock, UnetrUpBlock
from monai.utils import ensure_tuple_rep, look_up_option, optional_import
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from monai.networks.nets.swin_unetr import *
# from . import vit_seg_configs as configs
# from .vit_seg_modeling_resnet_skip import ResNetV2

logger = logging.getLogger(__name__)


ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"
def swish(x):
    return x * torch.sigmoid(x)
ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}
from mamba_ssm import Mamba
from monai.networks.layers.utils import get_act_layer


class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim, shallow=True):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        if shallow:
            self.act = get_act_layer(name="gelu")
        else:
            self.act = get_act_layer(name="swish")
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class SFM(nn.Module):
    def __init__(self, in_channles, shallow=True) -> None:
        super().__init__()

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channles)
        if shallow:
            self.nonliner = get_act_layer(name="gelu")
        else:
            self.nonliner = get_act_layer(name="swish")

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_channles)
        if shallow:
            self.nonliner2 = get_act_layer(name="gelu")
        else:
            self.nonliner2 = get_act_layer(name="swish")

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_channles)
        if shallow:
            self.nonliner3 = get_act_layer(name="gelu")
        else:
            self.nonliner3 = get_act_layer(name="swish")

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_channles)
        if shallow:
            self.nonliner4 = get_act_layer(name="gelu")
        else:
            self.nonliner4 = get_act_layer(name="swish")

    def forward(self, x):
        x_residual = x

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)

        return x + x_residual


class SlimUNETRBlockV2(nn.Module):
    def __init__(
        self, dim, d_state=16, d_conv=4, expand=2, head=4, num_slices=4, step=1
    ):
        super(SlimUNETRBlockV2, self).__init__()
        self.dim = dim
        self.step = step
        self.num_heads = head
        self.head_dim = dim // head
        self.norm = nn.LayerNorm(dim)
        if self.step != 3 and self.step != 2:
            self.compression = nn.Conv3d(
                in_channels=dim, out_channels=dim, kernel_size=3, stride=4, padding=0
            )
            self.upsample = nn.ConvTranspose3d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=3,
                stride=4,
                padding=0,
                output_padding=1,
            )
        elif self.step == 2:
            self.compression = nn.Conv3d(
                in_channels=dim, out_channels=dim, kernel_size=1, stride=2, padding=0
            )
            self.upsample = nn.ConvTranspose3d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=4,
                stride=2,
                padding=1,
                output_padding=0,
            )

        self.mamba = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
            # bimamba_type="v3",
            # nslices=num_slices,
            # nslices=num_slices,
        )
        self.qkv = nn.Conv3d(dim, dim * 3, kernel_size=1, bias=False)

    def forward(self, x):
        x_skip = x
        if self.step != 3:
            x = self.compression(x)
        B, C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)

        B, C, H, W, Z = x.shape
        q, k, v = (
            self.qkv(out)
            .view(B, self.num_heads, -1, H * W * Z)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k).softmax(-1)
        out = (v @ attn.transpose(-2, -1)).view(B, -1, H, W, Z)

        if self.step != 3:
            out = self.upsample(out)

        out = out + x_skip

        return out


class SlimMambaEncoder(nn.Module):
    def __init__(
        self,
        in_chans=4,
        kernel_sizes=[4, 2, 2, 2],
        depths=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        num_slices_list=[64, 32, 16, 8],
        out_indices=[0, 1, 2, 3],
        heads=[1, 2, 4, 4],
    ):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Conv3d(
            in_chans, dims[0], kernel_size=kernel_sizes[0], stride=kernel_sizes[0]
        )

        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(
                    dims[i],
                    dims[i + 1],
                    kernel_size=kernel_sizes[i + 1],
                    stride=kernel_sizes[i + 1],
                ),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        self.sfms = nn.ModuleList()
        cur = 0
        for i in range(4):
            shallow = True
            if i > 1:
                shallow = False
            sfm = SFM(dims[i], shallow)

            stage = nn.Sequential(
                *[
                    SlimUNETRBlockV2(
                        dim=dims[i],
                        num_slices=num_slices_list[i],
                        head=heads[i],
                        step=i,
                    )
                    for _ in range(depths[i])
                ]
            )

            self.stages.append(stage)

            self.sfms.append(sfm)
            cur += depths[i]

        self.out_indices = out_indices

        self.mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i_layer in range(4):
            self.norms.append(nn.InstanceNorm3d(dims[i_layer]))
            if i_layer >= 2:
                self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer], False))
            else:
                self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer], True))

    def forward(self, x):
        feature_out = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.sfms[i](x)

            feature_out.append(self.stages[i](x))

            if i in self.out_indices:
                x = self.norms[i](x)
                x = self.mlps[i](x)
        return x, feature_out


class TransposedConvLayer(nn.Module):
    def __init__(self, dim_in, dim_out, head, r):
        super(TransposedConvLayer, self).__init__()
        self.transposed1 = nn.ConvTranspose3d(dim_in, dim_out, kernel_size=r, stride=r)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=dim_out)
        self.transposed2 = nn.ConvTranspose3d(
            dim_out * 2, dim_out, kernel_size=1, stride=1
        )

    def forward(self, x, feature):
        x = self.transposed1(x)
        x = torch.cat((x, feature), dim=1)
        x = self.transposed2(x)
        x = self.norm(x)
        return x

class Encoder(nn.Module):
    def __init__(
            self,
            img_size,
            in_channels: 1,
            # out_channels: int,
            depths: Sequence[int] = (2, 2, 2, 2),
            num_heads: Sequence[int] = (3, 6, 12, 24),
            feature_size: int = 48,
            norm_name: str = "instance",
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            dropout_path_rate: float = 0.0,
            use_checkpoint: bool = True,
            spatial_dims: int = 3,
            downsample="merging",
            use_v2=False,
            conv_block: bool = True,
            res_block: bool = True,
    ):
        super(Encoder, self).__init__()
        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(2, spatial_dims)
        self.patch_size = patch_size
        window_size = ensure_tuple_rep(7, spatial_dims)

        self.num_layers = 12
        self.feat_size = tuple(img_d // p_d for img_d, p_d in zip(img_size, self.patch_size))
        self.hidden_size = feature_size
        self.classification = False

        self.vit = SwinTransformer(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            downsample=look_up_option(downsample, MERGING_MODE) if isinstance(downsample, str) else downsample,
            use_v2=use_v2,
        )

        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=48,
            out_channels=16 * 2,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=96,
            out_channels=16 * 4,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=192,
            out_channels=16 * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder5 = UnetrPrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=384,
            out_channels=16 * 16,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        # self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=feature_size, out_channels=out_channels)
        self.proj_axes = (0, spatial_dims + 1) + tuple(d + 1 for d in range(spatial_dims))
        self.proj_view_shape = list(self.feat_size) + [self.hidden_size]

    def forward(self, inputs):
        hidden_states_out = self.vit(inputs)
        x1 = hidden_states_out[0]
        enc1 = self.encoder2(x1)
        x2 = hidden_states_out[1]
        enc2 = self.encoder3(x2)
        x3 = hidden_states_out[2]
        enc3 = self.encoder4(x3)
        x4 = hidden_states_out[3]
        enc4 = self.encoder5(x4)
        # print(enc1.shape)
        # print(enc2.shape)
        # print(enc3.shape)
        # print(enc4.shape)
        feature_list = [enc1,enc2,enc3,enc4]
        return feature_list

class Mlp(nn.Module):
    def __init__(self, hidden_size=768):
        super(Mlp, self).__init__()
        self.fc1 = Linear(hidden_size, 3072)
        self.fc2 = Linear(3072, hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(0.1)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class Attention(nn.Module):
    def __init__(self, hidden_size=768,num_heads=4):
        super(Attention, self).__init__()
        # self.vis = vis
        self.num_attention_heads = num_heads
        self.attention_head_size = int(hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(hidden_size, self.all_head_size)
        self.key = Linear(hidden_size, self.all_head_size)
        self.value = Linear(hidden_size, self.all_head_size)

        self.out = Linear(hidden_size, hidden_size)
        self.attn_dropout = Dropout(0)
        self.proj_dropout = Dropout(0)

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, x_1,x_2):
        # mixed_query_layer = self.query(x_1)
        mixed_query_layer = self.query(x_2)
        mixed_key_layer = self.key(x_1)
        mixed_value_layer = self.value(x_1)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights



class Block(nn.Module):
    def __init__(self, hidden_size=768):
        super(Block, self).__init__()
        self.hidden_size = hidden_size
        self.up_sample = nn.ConvTranspose3d(hidden_size*2, hidden_size, 2, 2)
        self.attention_norm_x1 = LayerNorm(hidden_size, eps=1e-6)
        self.attention_norm_x2 = LayerNorm(hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(hidden_size, eps=1e-6)
        self.ffn = Mlp(hidden_size)
        self.attn = Attention(hidden_size)

    def forward(self, x_1, x_2):
        x_2 = self.up_sample(x_2)
        B, C, D, H, W = x_2.size()
        x_2 = x_2.flatten(2).transpose(-1, -2).contiguous().view(B * D * H * W, 1, C)
        B, C, D, H, W = x_1[0].size()
        x_1 = [x.flatten(2).transpose(-1,-2).contiguous().view(B*D*H*W,1,C) for x in x_1]
        x_1 = torch.concatenate(x_1,dim=1)

        h = x_2
        x_1 = self.attention_norm_x1(x_1)
        x_2 = self.attention_norm_x2(x_2)
        # print(x_1.shape,x_2.shape)
        x, weights = self.attn(x_1,x_2)
        # print(x.shape)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        x = x.reshape(B,D*H*W,C).transpose(-1,-2).contiguous().view(B,C,D,H,W)

        return x, weights

class Decoder(nn.Module):
    def __init__(self, feature_channel, num_layers=4, label_num=1, last_dim=256,image_size=64,out_channels=1):
        super(Decoder, self).__init__()
        self.layer = nn.ModuleList()
        Size = image_size//16
        for i in range(num_layers):
            layer = Block(feature_channel*2**(num_layers-1-i))
            self.layer.append(layer)
        self.query_embedding = nn.Embedding(label_num,last_dim*2*Size*Size*Size)
        self.map = nn.Conv3d(feature_channel,out_channels=out_channels,kernel_size=1,stride=1)


    def list_reshape(self,hidden):
        result = []
        for i in range(len(hidden[0])):
            feature_list = []
            for j in range(len(hidden)):
                feature_list.append(hidden[j][i])
            result.append(feature_list)
        return result

    def forward(self, hidden_list, label):
        hidden_list = self.list_reshape(hidden_list)
        B,C,D,H,W = hidden_list[-1][-1].size()
        # print(B,C,D,H,W)
        # query = torch.ones(B,C*2,H//2,W//2) * query #把torch.one
        query = self.query_embedding(label).squeeze(1)
        # query = query.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1,2,D//2,H//2,W//2)
        query = query.contiguous().view(B,C*2,D//2,H//2,W//2)
        # print("query.shape:",query.shape)
        for i in range(len(self.layer)):
            query, weights = self.layer[i](hidden_list[-i-1],query)
            # print("query.shape:",query.shape)
        output = self.map(query)
        return output

class CrossSeg3D(nn.Module):
    def __init__(self, feature_channel=64, num_layers=4,img_sz=96,out_channel=4):
        super().__init__()

        self.encoder = SlimMambaEncoder(
            in_chans=1,
            kernel_sizes=[1, 2, 2, 2],
            depths=[1, 1, 1, 1],
            dims=[feature_channel,feature_channel*2,feature_channel*4,feature_channel*8],
            num_slices_list=[64, 32, 16, 8],
            out_indices=[0, 1, 2, 3],
            heads=[1, 2, 4, 4],
        )
        self.last_dim = feature_channel*8
        self.decoder = Decoder(feature_channel,num_layers,last_dim=self.last_dim,image_size=img_sz,out_channels=out_channel)

    def forward(self, inputs,seg_query):
        encoder_num = inputs.size()[1]
        hidden_state_list = []
        for i in range(encoder_num):
            _, hidden = self.encoder(inputs[:, i:i + 1,:, :, :])
            hidden_state_list.append(hidden)
        output = self.decoder(hidden_state_list,seg_query)
        return output

if __name__ == "__main__":
    device = torch.device('cuda:0')
    model = CrossSeg3D(feature_channel=32,num_layers=4,img_sz=96,out_channel=4).to(device)
    input = torch.ones([1,1,96,96,96]).to(device)
    seg_query = torch.tensor([[0]]).to(device)
    print(input.shape)
    print(seg_query.shape)

    num_params = 0
    for param in model.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)

    # from thop import profile
    # flops, params = profile(model, inputs=(input,seg_query,))
    # print(f"FLOPs: {flops}")
    # print(f"Params: {params}")

    model.eval()
    with torch.no_grad():
        output = model(input,seg_query)
        print(output.shape)


    # def freeze_encoder(model):
    #     for param in model.encoder.parameters():
    #         param.requires_grad = False
    #     for param in model.decoder.parameters():
    #         param.requires_grad = True
    #
    # # 解冻解码器
    # def unfreeze_decoder(model):
    #     for param in model.decoder.parameters():
    #         param.requires_grad = True
    #     for param in model.encoder.parameters():
    #         param.requires_grad = False