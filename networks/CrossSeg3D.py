from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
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

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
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
    def __init__(self,
                 in_channel,
                 n_layers=4,
                 feature_channel=64,
                 kernel_size=3,
                 stride=1,
                 padding=1):
        super(Encoder, self).__init__()

        self.input_encoder = nn.Sequential(
            nn.Conv3d(in_channel, feature_channel, kernel_size, stride, padding),
            nn.ReLU(feature_channel),
            nn.Conv3d(feature_channel, feature_channel, kernel_size, stride, padding),
            nn.ReLU(feature_channel),
        )

        self.layer = nn.ModuleList()
        for i in range(n_layers-1):
            layer = nn.Sequential(
            nn.Conv3d(feature_channel*2**i, feature_channel*2**(i+1), kernel_size, stride, padding),
            nn.ReLU(feature_channel*2**(i+1)),
            nn.Conv3d(feature_channel*2**(i+1), feature_channel*2**(i+1), kernel_size, stride, padding),
            nn.ReLU(feature_channel*2**(i+1)),
            nn.MaxPool3d(kernel_size=2))
            self.layer.append(copy.deepcopy(layer))
            if i == n_layers-2:
                self.last_dim = feature_channel*2**(i+1)

    def forward(self, inputs):
        output = self.input_encoder(inputs)
        # print(output.shape)
        feature_list = [output]
        for block in self.layer:
            output = block(output)
            # print(output.shape)
            feature_list.append(output)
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
        # print("query_layer.shape:",query_layer.shape)
        # print("key_layer.shape:", key_layer.shape)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        # print("attention_scores.shape:", attention_scores.shape)
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # print("attention_scores.shape:", attention_scores.shape)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs
        attention_probs = self.attn_dropout(attention_probs)
        # print("weights.shape:",weights.shape)

        context_layer = torch.matmul(attention_probs, value_layer)
        print("context_layer.shape:",context_layer.shape)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        # print(new_context_layer_shape)
        context_layer = context_layer.view(*new_context_layer_shape)
        # print("context_layer.shape:",context_layer.shape)
        attention_output = self.out(context_layer)
        # print(attention_output.shape)
        attention_output = self.proj_dropout(attention_output)
        # print(attention_output.shape)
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
        print(x.shape)
        print(weights.shape)
        x = x.reshape(B,D*H*W,C).transpose(-1,-2).contiguous().view(B,C,D,H,W)
        print("x,shape:",x.shape)

        return x, weights

class Decoder(nn.Module):
    def __init__(self, fearure_channel, num_layers=4, label_num=30, last_dim=512):
        super(Decoder, self).__init__()
        self.layer = nn.ModuleList()
        for i in range(num_layers):
            layer = Block(fearure_channel*2**(num_layers-1-i))
            self.layer.append(layer)
        self.query_embedding = nn.Embedding(label_num,last_dim)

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
        weights_list = []
        query_list = []
        # print(B,C,D,H,W)
        # query = torch.ones(B,C*2,H//2,W//2) * query #把torch.one
        query = self.query_embedding(label).squeeze(1)
        query = query.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1,2,D//2,H//2,W//2)
        # print("query.shape:",query.shape)
        for i in range(len(self.layer)):
            query, weights = self.layer[i](hidden_list[-i-1],query)
            weights_list.append(weights)
            query_list.append(query)
            # print("query, weight, shape:", query.shape,weights.shape)
        return query, weights_list,query_list

class CrossSeg3D(nn.Module):
    def __init__(self, feature_channel=64, num_layers=4,output_channel=4):
        super().__init__()

        self.encoder = Encoder(in_channel=1,feature_channel=feature_channel,n_layers=num_layers)
        self.last_dim = self.encoder.last_dim
        self.decoder = Decoder(feature_channel,num_layers,last_dim=self.last_dim)
        self.map = nn.Conv3d(feature_channel,out_channels=output_channel,kernel_size=1,stride=1)

    def forward(self, inputs, seg_query=False):
        # if not seg_query:
        #     B,C,S,W,H = inputs.size()
        #     seg_query = np.ones((B,1)).astype(np.int32)
        #     seg_query = torch.from_numpy(seg_query).to(inputs.device)
        encoder_num = inputs.size()[1]
        hidden_state_list = []
        for i in range(encoder_num):
            hidden_state_list.append(self.encoder(inputs[:, i:i + 1,:, :, :]))
        query,weight_list,query_list = self.decoder(hidden_state_list,seg_query)
        output = self.map(query)
        return output,hidden_state_list,query_list

if __name__ == "__main__":
    device = torch.device('cuda:0')
    model = CrossSeg3D(feature_channel=32,num_layers=4,output_channel=1).to(device)
    input = torch.ones([1,4,64,64,64]).to(device)
    seg_query = torch.tensor([[5]]).to(device)
    print(input.shape)
    print(seg_query.shape)

    # from thop import profile

    # flops, params = profile(model, input, seg_query)
    # print(f"FLOPs: {flops}")
    # print(f"Params: {params}")

    output = model(input, seg_query)
    print(output.shape)