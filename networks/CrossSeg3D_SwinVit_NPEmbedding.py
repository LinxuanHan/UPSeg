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
    def __init__(self, fearure_channel, num_layers=4, label_num=30, last_dim=512,image_size=128):
        super(Decoder, self).__init__()
        self.layer = nn.ModuleList()
        Size = image_size//16
        for i in range(num_layers):
            layer = Block(fearure_channel*2**(num_layers-1-i))
            self.layer.append(layer)
        self.query_embedding = nn.Embedding(label_num,last_dim*2*Size*Size*Size)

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
        print(B,C,D,H,W)
        # query = torch.ones(B,C*2,H//2,W//2) * query #把torch.one
        query = self.query_embedding(label).squeeze(1)
        # query = query.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1,2,D//2,H//2,W//2)
        query = query.contiguous().view(B,C*2,D//2,H//2,W//2)
        print("query.shape:",query.shape)
        for i in range(len(self.layer)):
            query, weights = self.layer[i](hidden_list[-i-1],query)
            print("query.shape:",query.shape)
        return query

class CrossSeg3D(nn.Module):
    def __init__(self, feature_channel=64, num_layers=4,img_sz=128):
        super().__init__()

        self.encoder = Encoder(in_channels=1,img_size=(img_sz,img_sz,img_sz))
        self.last_dim = 256
        self.decoder = Decoder(feature_channel,num_layers,last_dim=self.last_dim,image_size=img_sz)
        self.map = nn.Conv3d(feature_channel,out_channels=2,kernel_size=1,stride=1)

    def forward(self, inputs,seg_query):
        encoder_num = inputs.size()[1]
        hidden_state_list = []
        for i in range(encoder_num):
            hidden_state_list.append(self.encoder(inputs[:, i:i + 1,:, :, :]))
        query = self.decoder(hidden_state_list,seg_query)
        output = self.map(query)
        return output

if __name__ == "__main__":
    device = torch.device('cuda:0')
    model = CrossSeg3D(feature_channel=32,num_layers=4).to(device)
    input = torch.ones([1,4,128,128,128]).to(device)
    seg_query = torch.tensor([[0]]).to(device)
    print(input.shape)
    print(seg_query.shape)

    num_params = 0
    for param in model.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)

    model.eval()
    with torch.no_grad():
        output = model(input,seg_query)
        print(output.shape)