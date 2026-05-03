from collections import OrderedDict
from typing import Tuple, Union
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x, key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )

        return x[0]


class ModifiedResNet(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.avgpool = nn.AvgPool2d(2)
        self.relu = nn.ReLU(inplace=True)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            for conv, bn in [(self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)]:
                x = self.relu(bn(conv(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x)

        return x



def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class AfterReconstruction(nn.Identity):
    def __init__(self, inplanes):
        super().__init__()
        self.inplanes = inplanes

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, dropout = 0.):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.ln_1 = LayerNorm(d_model)
        
        self.drop_path = DropPath(dropout) if dropout > 0. else nn.Identity()
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        # x: 50 bT c
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor, use_checkpoint=False):
        # MHSA
        if use_checkpoint:
            attn_out = checkpoint(self.attention, self.ln_1(x))
            x = x + self.drop_path(attn_out)
        else:
            x = x + self.drop_path(self.attention(self.ln_1(x)))

        # FFN
        if use_checkpoint:
            mlp_out = checkpoint(self.mlp, self.ln_2(x))
            x = x + self.drop_path(mlp_out)
        else:
            x = x + self.drop_path(self.mlp(self.ln_2(x)))
        return x
class ResidualAttentionBlock_MaPLe(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, design_details=None,
                 text_layer=False, i=0):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        # For the first iteration i, we do not need to add the learnable parameters here
        # as it will be added in the beginning, for both text and the vision branch
        self.text_layer = text_layer
        self.attn_mask = attn_mask
        # This must be consistent with the config file prompt
        self.compound_prompt_nctx = design_details['maple_length']
        if i == 0:
            self.first_layer = True
        else:
            self.first_layer = False

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, inputs):
        # For the first layer, we do not need to add any duplicate, as it is already added
        # as the shallow version
        x = inputs[0]
        compound_prompts_deeper = inputs[1]
        counter = inputs[2]
        if not self.first_layer:
            if len(compound_prompts_deeper) > 0:
                # This means that deeper compound prompts are turned on
                # Here it behaves differently for text and visual side
                # Forward function is same for both

                if not self.text_layer:
                    # First check if the ith layer needs compound prompts or not
                    if not (counter > len(compound_prompts_deeper) - 1):
                        # Remove the outputs produced by learnable tokens of previous layer
                        # prefix = x[:x.shape[0] - self.compound_prompt_nctx, :, :]
                        # Create/configure learnable tokens of this layer
                    
                        # Add the learnable tokens of this layer with the input, by replacing previous
                        # layer learnable tokens
                        # x = torch.cat([prefix, visual_context], dim=0)
                       
                         # Remove the outputs produced by learnable tokens of previous layer
                        # Create/configure learnable tokens of this layer
                        visual_context = compound_prompts_deeper[counter]  # extract the correct index
                        # print(visual_context.shape)
                        visual_context = visual_context.permute(1, 0, 2).half()
                        # Add the learnable tokens of this layer with the input, by replacing previous
                        # layer learnable tokens
                        # x = torch.cat([prefix, visual_context], dim=0)
                        x = torch.cat([x[:1, :, :],visual_context,x[self.compound_prompt_nctx+1:, :, :]], dim=0)

                        # Once done, update the counter, so that the next time, it does not use same learnable tokens
                        counter += 1
                else:
                    # First check if the ith layer needs compound prompts or not
                    if not (counter > len(compound_prompts_deeper) - 1):
                        # Appending the learnable tokens in different way
                        # x -> [77, NCLS, DIM]
                        # First remove the learnable tokens from previous layer
                        prefix = x[:1, :, :]
                        suffix = x[1 + self.compound_prompt_nctx:, :, :]
                        # Create/configure learnable tokens of this layer
                        textual_context = compound_prompts_deeper[counter]
                        # print(x.shape) #77, 32, 512
                        textual_context = textual_context.expand(x.shape[1], -1, -1).permute(1, 0, 2).half()
                        # Add the learnable tokens of this layer with the input, replaced by previous
                        # layer learnable tokens
                        x = torch.cat([prefix, textual_context, suffix], dim=0)
                        # Once done, update the counter, so that the next time, it does not use same learnable tokens
                        counter += 1
        x = x + self.attention(self.ln_1(x))
        if not self.text_layer and not (counter-1 > len(compound_prompts_deeper) - 1):
                # x = torch.cat((x[:1, :, :], x[self.compound_prompt_nctx+1:x.shape[0] - self.compound_prompt_nctx,: , :]), dim=0)
            x = x[:x.shape[0] - self.compound_prompt_nctx, :, :]
        x = x + self.mlp(self.ln_2(x))
        return [x, compound_prompts_deeper, counter]

class Transformer(nn.Module):
    def __init__(self,  width: int, layers: int, heads: int, attn_mask: torch.Tensor = None, dropout=None, prompts_needed=0,
                 text_layer=False, design_details=None):
        super().__init__()
        if dropout is None:
            dropout = [0.0 for i in range(layers)] 
        print('dropout used:{}'.format(dropout))
        self.width = width
        self.layers = layers
        if design_details is None:
            self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask, dropout=dropout[i]) for i in range(layers)])
        else:
            self.resblocks = nn.Sequential(
                *[ResidualAttentionBlock_MaPLe(width, heads, attn_mask, design_details, text_layer, i)
                  for i in range(layers)])
        self.grad_checkpointing = True

    def forward(self, x: torch.Tensor):
        for r in self.resblocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(r, x)
            else:
                x = r(x)
        return x


class VisualTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, 
                 output_dim: int,dropout = None,joint=False, emb_dropout = 0., T=8,in_channels=3):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.dropout = nn.Dropout(emb_dropout)
        self.ln_pre = LayerNorm(width)
        self.emb_dropout = emb_dropout
        self.joint = joint
        if joint:
            print('=====using space-time attention====')
            self.T = T
            self.time_embedding = nn.Parameter(scale * torch.randn(T, width))  # pos emb
        if emb_dropout > 0:
            print('emb_dropout:{}'.format(emb_dropout))

        ## Attention Blocks
        self.transformer = Transformer(width, layers, heads, dropout=dropout,design_details=None)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        
        if self.joint:
            from einops import rearrange
            B = x.shape[0] // self.T
            cls_tokens = x[:B, 0, :].unsqueeze(1)  # only one cls_token
            x = x[:,1:]
            x = rearrange(x, '(b t) n c -> (b n) t c',b=B,t=self.T)
            x = x + self.time_embedding.to(x.dtype)   # temporal pos emb
            x = rearrange(x, '(b n) t c -> b (n t) c',b=B,t=self.T)
            x = torch.cat((cls_tokens, x), dim=1)

        if self.emb_dropout > 0:
            x = self.dropout(x)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        cls_x = self.ln_post(x[:, 0, :])
        if self.proj is not None:
            cls_x = cls_x @ self.proj
        all_features= self.ln_post(x[:, 1:, :]) @ self.proj    
        return cls_x,all_features
    
class VisionTransformer_MaPLe(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int,
                 design_details,in_channels=3):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)                         
        self.VPT_shallow = True
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        # hyper-parameter if need to add prompt embeddings inside to the input
        # of transformer block or not:
        self.prompt_till_layer_visual = 0
        
        self.transformer = Transformer(width, layers, heads, design_details=design_details)
        self.compound_prompt_nctx = 9
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor, shared_ctx, compound_deeper_prompts):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat(
            [self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)

        # After positional embeddings, we will attach prompts with the model, remember only those
        # are trainable parameters here in whole image encoder.
        if self.VPT_shallow:
            visual_ctx = shared_ctx.half()
            # x = torch.cat([x, visual_ctx], dim=1)
            x = torch.cat([x[:, :1, :],visual_ctx,x[:, self.compound_prompt_nctx + 1:, :]], dim=1)
             

        else:
            assert self.prompt_till_layer_visual == 0

        # Normal code as before
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        # Again combine the inputs, so nn.sequential can work
        outputs = self.transformer([x, compound_deeper_prompts, 0])  # third argument is counter
        x = outputs[0]
        x = x.permute(1, 0, 2)  # LND -> NLD

        cls_x = self.ln_post(x[:, 0, :])
        if self.proj is not None:
            cls_x = cls_x @ self.proj
        all_features= self.ln_post(x[:, 1:, :]) @ self.proj  
        

        return cls_x,all_features
    
    
    

import math
from functools import reduce
from operator import mul
import torch
import torch.nn as nn
from timm.models.layers import drop_path, to_2tuple, trunc_normal_
from timm.models.layers import trunc_normal_ as __call_trunc_normal_



class PatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None, flatten=True):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        # allow different input size
        # B, C, H, W = x.shape
        # _assert(H == self.img_size[0], f"Input image height ({H}) doesn't match model ({self.img_size[0]}).")
        # _assert(W == self.img_size[1], f"Input image width ({W}) doesn't match model ({self.img_size[1]}).")
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x



class PatchEmbedding(nn.Module):
    def __init__(self, input_resolution, patch_size, width, in_channels=3, emb_dropout=0.):
        super().__init__()
        self.input_resolution = input_resolution
        self.in_channels = in_channels
        
        # 计算网格尺寸
        self.grid_size = input_resolution // patch_size
        assert input_resolution % patch_size == 0, "Input resolution must be divisible by patch size."
        
        # 定义卷积层
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=width, 
                               kernel_size=patch_size, stride=patch_size, bias=False)
        
        # 初始化位置编码
        scale = width ** -0.5
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(self.grid_size ** 2, width)  # 不包含类别 token
        )
        
        self.dropout = nn.Dropout(emb_dropout)
        self.emb_dropout = emb_dropout
    
    def forward(self, x):
        # 检查输入的分辨率是否正确
        if x.shape[-2:] != (self.input_resolution, self.input_resolution):
            raise ValueError(f"Input image resolution must be {self.input_resolution}x{self.input_resolution}, "
                             f"but got {x.shape[-2:]}")
        
        # 提取 patch
        x = self.conv1(x)  # shape = [batch_size, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [batch_size, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [batch_size, grid ** 2, width]
        
        # 检查 positional_embedding 的形状是否匹配
        if x.shape[1] != self.positional_embedding.shape[0]:
            raise ValueError(f"Shape mismatch: x has {x.shape[1]} patches, "
                             f"but positional_embedding has {self.positional_embedding.shape[0]} positions.")
        
        # 添加位置编码
        x = x + self.positional_embedding.to(x.dtype)
        
        # 应用 dropout（如果需要）
        if self.emb_dropout > 0:
            x = self.dropout(x)
            
        return x
    
    def load_clip_visual_weights(self, clip_model, mode='average'):
        """
        从CLIP模型中的VisualTransformer加载权重
        
        参数:
        - clip_model: 加载好权重的CLIP模型实例
        - mode: 当输入通道数为2时，处理权重的方式
               'average': 对RGB三通道权重取平均
               'first_two': 只使用前两个通道的权重
               'duplicate': 复制第一个通道的权重到两个通道
        """
        # 确保clip_model.visual是VisualTransformer
        if not hasattr(clip_model, 'visual') or not hasattr(clip_model.visual, 'conv1'):
            raise ValueError("提供的模型不包含预期的VisualTransformer结构")
        
        visual = clip_model.visual
        
        # 加载位置嵌入
        pretrained_positional_embedding = visual.positional_embedding.data.clone()
        if pretrained_positional_embedding.shape[0] == self.grid_size ** 2 + 1:
            # 如果预训练模型包含类别 token，则移除类别 token
            self.positional_embedding.data = pretrained_positional_embedding[1:].clone()
        else:
            self.positional_embedding.data = pretrained_positional_embedding.clone()
        
        # 处理卷积权重
        pretrained_weight = visual.conv1.weight.data  # 形状为[width, 3, patch_size, patch_size]
        
        if self.in_channels == 3:
            # 如果输入通道为3，直接复制
            self.conv1.weight.data = pretrained_weight.clone()
        elif self.in_channels == 2:
            # 如果输入通道为2，根据指定模式处理权重
            if mode == 'average':
                avg_weight = pretrained_weight.mean(dim=1, keepdim=True)  # 对RGB通道取平均
                self.conv1.weight.data = torch.cat([avg_weight, avg_weight], dim=1)  # 复制为2个通道
            elif mode == 'first_two':
                self.conv1.weight.data = pretrained_weight[:, :2, :, :].clone()
            elif mode == 'duplicate':
                first_channel = pretrained_weight[:, 0:1, :, :].clone()
                self.conv1.weight.data = torch.cat([first_channel, first_channel], dim=1)
            else:
                raise ValueError(f"不支持的权重转换模式: {mode}")
        else:
            raise ValueError(f"不支持的输入通道数: {self.in_channels}")
            
        return self



class CrossModalInteractionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        # BP→I帧注意力
        self.attn_bp2ctx = nn.MultiheadAttention(width, heads)
        # I帧→BP注意力
        self.attn_ctx2bp = nn.MultiheadAttention(width, heads)
        
        # 前馈网络
        self.mlp = nn.Sequential(
            nn.Linear(width, width*4),
            nn.GELU(),
            nn.Linear(width*4, width)
        )
        self.norm1 = LayerNorm(width)
        self.norm2 = LayerNorm(width)

    def forward(self, f_bp, ctx):
        """双向交叉注意力"""
        # BP作为query关注I帧特征
        bp_updated, _ = self.attn_bp2ctx(
            query=f_bp.permute(1,0,2),
            key=ctx.permute(1,0,2),
            value=ctx.permute(1,0,2)
        )
        bp_updated = self.norm1(f_bp + bp_updated.permute(1,0,2))
        
        # I帧关注BP特征
        ctx_updated, _ = self.attn_ctx2bp(
            query=ctx.permute(1,0,2),
            key=bp_updated.permute(1,0,2),
            value=bp_updated.permute(1,0,2)
        )
        ctx_updated = self.norm1(ctx + ctx_updated.permute(1,0,2))
        
        # 前馈增强
        bp_out = self.norm2(bp_updated + self.mlp(bp_updated))
        ctx_out = self.norm2(ctx_updated + self.mlp(ctx_updated))
        return bp_out, ctx_out
    

class InteractiveActionEncoder(nn.Module):
    def __init__(self, width=512, layers=1, heads=8, n_bp=512):
        super().__init__()
        self.width = width
        
        # 交叉注意力模块堆叠
        self.interaction_blocks = nn.ModuleList([
            CrossModalInteractionBlock(width, heads) 
            for _ in range(layers)
        ])
        
        # 维度对齐投影
        self.bp_proj = nn.Linear(width, width)
        self.ctx_proj = nn.Linear(width, width)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, n_bp, width))
        
        # 输出处理
        self.ln = LayerNorm(width)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, f_bp, all_features1):
        """
        Args:
            f_bp: [512, 512]  (运动+残差融合特征)
            all_features1: [512, 198, 512] (I帧时空特征)
        Returns:
            f_act: [512, 512] (交互后的动作特征)
        """
        # 维度对齐处理
        f_bp = self.bp_proj(f_bp).unsqueeze(1)  # [512,512] -> [512,1,512]
        ctx = self.ctx_proj(all_features1)       # [512,198,512]
        
        # 添加位置信息
        f_bp = f_bp + self.pos_embed[:, :1]  # 为BP添加位置编码
        ctx = ctx + self.pos_embed           # 为I帧特征添加位置编码
        
        # 多层级交互
        for block in self.interaction_blocks:
            f_bp, ctx = block(f_bp, ctx)
        
        # 特征聚合
        f_act = torch.cat([f_bp, ctx.mean(dim=1, keepdim=True)], dim=1)  # [512,2,512]
        f_act = self.pool(f_act.permute(0,2,1)).squeeze(-1)  # [512,512]
        return self.ln(f_act)

class GatedWeightedFusion(nn.Module):
    def __init__(self, input_dim):
        super(GatedWeightedFusion, self).__init__()
        self.gating_network = nn.Linear(input_dim, 3)  # 3个输入向量
        self.softmax = nn.Softmax(dim=1)

    def forward(self, vectors):
        # vectors: list of tensors, 每个tensor的形状为 (batch_size, input_dim)
        assert len(vectors) == 3, "必须输入3个向量"
        
        # 检查输入向量的维度是否一致
        for vector in vectors:
            assert vector.shape[1] == vectors[0].shape[1], "输入向量的维度必须一致"
        
        # 计算门控权重
        gating_input = torch.cat(vectors, dim=1)
        gate_weight = self.gating_network(gating_input)
        weights = self.softmax(gate_weight)
        
        # 分割权重
        w1, w2, w3 = torch.split(weights, 1, dim=1)
        
        # 加权融合
        fused_vector = w1 * vectors[0] + w2 * vectors[1] + w3 * vectors[2]
        
        return fused_vector

class CLIP(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 # vision
                 image_resolution: int,
                 vision_layers: Union[Tuple[int, int, int, int], int],
                 vision_width: int,
                 vision_patch_size: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 joint=False,
                 tm=None, T=8,dropout = 0., emb_dropout = 0.,
                 ):
        super().__init__()

        self.context_length = context_length
        
        design_details = {"trainer": 'MaPLe',
                      "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0,
                      "language_ctx": 0,
                      "maple_length": 2}
        trainer = design_details['trainer']

        if dropout > 0.:
            dpr = [x.item() for x in torch.linspace(0, dropout, vision_layers)]  # stochastic depth decay rule
        else:
            dpr = None

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width
            )


        else:
            vision_heads = vision_width // 64
            if trainer == "MaPLe":
                self.visual = VisionTransformer_MaPLe(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=vision_layers,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    design_details=design_details
                )
                self.residual_encoder = VisionTransformer_MaPLe(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=2,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    design_details=design_details
                )
                self.moton_encoder = VisionTransformer_MaPLe(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=2,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    design_details=design_details,
                    in_channels=2
                )
                # self.residual_encoder = VisualTransformer(
                #     input_resolution=image_resolution,
                #     patch_size=64,
                #     width=vision_width, 
                #     layers=2, 
                #     heads=8,
                #     output_dim=embed_dim,
                #     joint=joint,dropout=dpr,
                #     emb_dropout=emb_dropout,
                #     T=T,
                # )
                # self.moton_encoder = VisualTransformer(
                #     input_resolution=image_resolution,
                #     patch_size=64,
                #     width=vision_width, 
                #     layers=2, 
                #     heads=8,
                #     output_dim=embed_dim,
                #     joint=joint,dropout=dpr,
                #     emb_dropout=emb_dropout,
                #     T=T,
                #     in_channels=2,
                # )
            else:
                self.visual = VisualTransformer(
                    input_resolution=image_resolution,
                    patch_size=vision_patch_size,
                    width=vision_width,
                    layers=vision_layers,
                    heads=vision_heads,
                    output_dim=embed_dim,
                    joint=joint,dropout=dpr,
                    emb_dropout=emb_dropout,
                    T=T,
                )

        prompt_till_layer_text = design_details['language_depth']
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
            prompts_needed=prompt_till_layer_text,
            text_layer=True,
            design_details=design_details
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)
        
        self.dropout = nn.Dropout(emb_dropout)
        self.emb_dropout = emb_dropout
        
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.T = T
        # self.action_encoder = InteractiveActionEncoder(width=512, n_bp=198)
        
        # self.gate = nn.Sequential(
        #     nn.Linear(512*3, 512),  # 将拼接后的特征映射到原始维度
        #     nn.Sigmoid()                # 输出[0,1]区间的权重
        # )
        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)
                        
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image1,cross,shared_ctx,deep_compound_prompts_vision):
        f_iframe,all_features1 = self.visual(image1.type(self.dtype), shared_ctx, deep_compound_prompts_vision)
        # f_res, all_features2 = self.residual_encoder(image2.type(self.dtype),shared_ctx, deep_compound_prompts_vision)
        # f_mv, all_features3 = self.moton_encoder(image3.type(self.dtype),shared_ctx, deep_compound_prompts_vision)
        # f_i = f_iframe.view(32,16,-1)
        # f_res = f_res.view(32,16,-1)
        # f_mv = f_mv.view(32,16,-1)
        
        # f_bp = f_mv + f_res
        # f_act = self.action_encoder(f_bp,all_features1)
        # combined = torch.cat([f_iframe, f_res,f_mv], dim=-1)
        # print(f'f_res={f_res.shape}f_mv={f_mv.shape}')
        #生成门控权重 [B,N,D]
        # gate_weight = self.gate(combined)
        # fused_feat = self.fusion_module([f_iframe, f_res, f_mv])
        # w1, w2, w3 = torch.split(gate_weight, 1, dim=1)
        # # 加权融合 (element-wise gating)
        # fused_feat = w1 * f_iframe + w2 * f_res + w3 * f_mv
        # fused_feat = fused_feat + f_iframe
        # # fused_feat = f_iframe @ f_act.t()  
        return f_iframe
        # image_feats = 0.7*f_iframe + 0.2*f_res+0.1*f_mv
        #f_iframe=torch.Size([512, 512])f_act=torch.Size([512, 512])
        #f_bp=torch.Size([512, 512])all_features1=torch.Size([512, 198, 512])
        # print(f'f_iframe={f_iframe.shape}f_act={f_act.shape}')
        # exit()
        


    def encode_text(self, prompts, tokenized_prompts, deep_compound_prompts_text,return_token=False):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass
        combined = [x, deep_compound_prompts_text, 0]  # third argument is the counter which denotes depth of prompt
        outputs = self.transformer(combined)
        x = outputs[0]  # extract the x back from here
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        text_token = x @ self.text_projection 
        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        
        if return_token:
            return x, text_token
        else:
            return x, None 


    def forward(self, image1,cross, text, prompts,shared_ctx,deep_compound_prompts_vision,deep_compound_prompts_text,return_token=False):
        image_feats = self.encode_image(image1,cross,shared_ctx,deep_compound_prompts_vision)
        cls_feat, text_feats = self.encode_text(prompts, text, deep_compound_prompts_text,return_token)
        return image_feats, cls_feat, text_feats, self.logit_scale.exp()


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict, tm=None,T=8,dropout=0., joint=False,emb_dropout=0.,pretrain=True):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)        
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))
    
    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
        tm=tm, T=T, joint=joint,
        dropout=dropout, emb_dropout=emb_dropout,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]


    convert_weights(model)
    if pretrain:
        print('loading clip pretrained model!')
        if joint:  #or emb_dropout>0 or dropout>0
            model.load_state_dict(state_dict,strict=False)
        else:
            model.load_state_dict(state_dict,strict=False)
    else:
        print('not using full clip pretrained model, only visual!')
        
        for k in list(state_dict.keys()):
            if not k.find("visual")>-1: 
                state_dict.pop(k)

        model.load_state_dict(state_dict,strict=False)

    return model.eval()

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])