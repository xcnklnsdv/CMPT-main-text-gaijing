import os.path as osp
from collections import OrderedDict
import math
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from einops import rearrange
_tokenizer = _Tokenizer()
from utils.utils import token2feature, feature2token
class Fovea(nn.Module):
    
    def __init__(self, smooth=False):
        super().__init__()

        self.softmax = nn.Softmax(dim=-1)

        self.smooth = smooth
        if smooth:
            self.smooth = nn.Parameter(torch.zeros(1) + 10.0)

    def forward(self, x):
        '''
            x: [batch_size, features, k]
         '''
        b, c, h, w = x.shape
        x = x.contiguous().view(b, c, h*w)

        if self.smooth:
            mask = self.softmax(x * self.smooth)
        else:
            mask = self.softmax(x)
        output = mask * x
        output = output.contiguous().view(b, c, h, w)

        return output

class Prompt_block(nn.Module, ):
    def __init__(self, inplanes=None, hide_channel=None, smooth=False):
        super(Prompt_block, self).__init__()
        self.conv0_0 = nn.Conv2d(in_channels=inplanes, out_channels=hide_channel, kernel_size=1, stride=1, padding=0)
        self.conv0_1 = nn.Conv2d(in_channels=inplanes, out_channels=hide_channel, kernel_size=1, stride=1, padding=0)
        self.conv1x1 = nn.Conv2d(in_channels=hide_channel, out_channels=inplanes, kernel_size=1, stride=1, padding=0)
        self.fovea = Fovea(smooth=smooth)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x,y):
        """ Forward pass with input x. """
        x0 = x 
        x0 = self.conv0_0(x0)
        # print(x0.shape) #[512, 8, 14, 14]
        x1 = y
        x1 = self.conv0_1(x1)
        x0 = self.fovea(x0) + x1

        return self.conv1x1(x0)

class Prompt_block_sccp(nn.Module, ):
    def __init__(self, inplanes=None, hide_channel=None, smooth=False):
        super(Prompt_block_sccp, self).__init__()
        self.conv0_0 = nn.Conv2d(in_channels=inplanes, out_channels=hide_channel, kernel_size=1, stride=1, padding=0)
        self.conv0_1 = nn.Conv2d(in_channels=inplanes, out_channels=hide_channel, kernel_size=1, stride=1, padding=0)
        self.conv1_0 = nn.Conv2d(in_channels=hide_channel, out_channels=inplanes, kernel_size=1, stride=1, padding=0)
        self.conv1_1 = nn.Conv2d(in_channels=hide_channel, out_channels=inplanes, kernel_size=1, stride=1, padding=0)
        self.fovea1 = Fovea(smooth=smooth)
        self.fovea2 = Fovea(smooth=smooth)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x,y):
         # x0 = token2feature(mv_token)
        # x1 = token2feature(res_token)
        """ Forward pass with input x. """
        x0 = token2feature(x)
        x0 = self.conv0_0(x0)
        # print(x0.shape) #[512, 8, 14, 14]
        x1 = token2feature(y)
        x1 = self.conv0_1(x1)
        x_0 = self.fovea1(x1) + x0
        # x_1 = self.fovea2(x1) + x0
        x_0 = feature2token(self.conv1_0(x_0))
        x_1 = feature2token(self.conv1_1(x1))
        
        return x_0,x_1
    
class MultiModalCompressPromptLearner(nn.Module):
    def __init__(self,cfg, classnames, clip_model,alpha=96):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.prompt.n_ctx     
        ctx_init = cfg.prompt.ctx_init
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]   #取 CLIP 文本特征维度,通常 CLIP ViT-B/16 文本维度是 512,所以这里 ctx_dim 一般是 512
        #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        v_dim = 768
        self.num_prompt_experts = 6
        self.dynamic_proj = nn.Sequential(
            nn.Linear(2 * v_dim, ctx_dim),
            nn.ReLU(inplace=True)
            # nn.Linear(ctx_dim, ctx_dim)
        )
        self.dynamic_heads = nn.ModuleList(
            nn.Linear(ctx_dim, ctx_dim) for _ in range(self.num_prompt_experts )
        )


        self.mv_conv = nn.Conv1d(in_channels=v_dim, out_channels=v_dim // alpha, kernel_size=1)
        self.res_conv = nn.Conv1d(in_channels=v_dim, out_channels=v_dim // alpha, kernel_size=1)
        self.mv_up = nn.Conv1d(in_channels=v_dim // alpha, out_channels=v_dim, kernel_size=1)
        self.res_up = nn.Conv1d(in_channels=v_dim // alpha, out_channels=v_dim, kernel_size=1)
        self.learnable_param = nn.Parameter(torch.ones(v_dim // alpha))  # 可以根据需要调整初始化方式
        
        # Also make corresponding projection layers, for each prompt
        single_layer = nn.Linear(v_dim, 512)
        self.compound_prompts_depth = 9 # max=12, but will create 11 such shared prompts
     
        # _get_clones 函数来创建多个相同的投影层，每个投影层对应一个深层提示
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)
        self.proj = nn.Linear(v_dim, 512) 
        #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # Default is 1, which is compound shallow prompting
        if ctx_init and (n_ctx) <= 4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print('MaPLe design: Multi-modal Prompt Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of MaPLe context words (tokens): {n_ctx}")
        

        #改进1---------------------------------
        #self.ctx = nn.Parameter(ctx_vectors)
        self.num_prompt_experts  = 6
        self.alpha_text = 0.4
        self.beta_text = 0.6
        self.ctx = nn.Parameter(ctx_vectors)
        self.delta = nn.Parameter(
            torch.randn(self.num_prompt_experts , n_ctx, ctx_dim, dtype=dtype) * 0.02
        )

        classnames = [name.replace("_", " ") for i,name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
     
        # These below parameters related to the shared prompts
        # Define the compound prompts for the deeper layers
    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts
        
    def sccp(self, mv_prompts, res_prompts):
        # mv_prompts = token2feature(mv_prompts)#[512, 768, 196]->[32,16,768,14,14]
        # res_prompts = token2feature(res_prompts)
        mv_prompts_3d = mv_prompts.permute(1, 2, 0)#[197, 768, 512]
        res_prompts_3d = res_prompts.permute(1, 2, 0)
        
        mv_prompt_conv = self.mv_conv(mv_prompts_3d)#([197, 8, 512]
        res_prompt_conv = self.res_conv(res_prompts_3d)
        
        res_m = res_prompt_conv * self.learnable_param.view(1, -1, 1)
        
        A = F.softmax(res_m, dim=-1)
        cross = A * mv_prompt_conv
        mv_prompt = self.mv_up(cross).permute(2, 0, 1) #[512, 197, 768]
        # print(mv_prompt.shape)
        res_prompt = self.res_up(res_prompt_conv).permute(2, 0, 1)
        cross = cross.permute(2, 0, 1)
        return mv_prompt, res_prompt,cross
    
    def mixed_sampling(self, prompt_tensor, num_tokens=2):
        # 保留第一个token（通常是CLS token）
        cls_token = prompt_tensor[:, 0:1, :]  # [512, 1, 768]
        
        # 对剩余token计算重要性
        rest_tokens = prompt_tensor[:, 1:, :]  # [512, 196, 768]
        importance = torch.norm(rest_tokens, p=2, dim=2)  # [512, 196]
        
        # 选择最重要的token
        _, top_indices = torch.topk(importance, k=num_tokens-1, dim=1)  # [512, num_tokens-1]
        top_indices = top_indices + 1  # 调整索引以考虑已移除的CLS token
        
        # 收集重要token
        batch_size = prompt_tensor.size(0)
        batch_indices = torch.arange(batch_size).unsqueeze(1).expand(-1, num_tokens-1).to(prompt_tensor.device)
        selected_tokens = prompt_tensor[batch_indices, top_indices]  # [512, num_tokens-1, 768]
        
        # 与CLS token拼接
        return torch.cat([cls_token, selected_tokens], dim=1)


    def orth_loss(self):
        delta = self.delta.view(self.num_prompt_experts , -1)  # [num_prompt_experts , n_ctx * ctx_dim]
        delta = F.normalize(delta, dim=-1)  # L2 normalize       
        gram = delta @ delta.t()  # [num_prompt_experts , num_prompt_experts ]
        eye = torch.eye(self.num_prompt_experts , device=gram.device, dtype=gram.dtype)
        loss = ((gram - eye) ** 2).sum() / (self.num_prompt_experts  * (self.num_prompt_experts  - 1))
        return loss


    def forward(self,mv_token, res_token): 
        ctx = self.ctx
       
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)
        cross_prompts = []
        mv_prompt,res_prompt,cross = self.sccp(mv_token,res_token)
       
        mean_mv = mv_prompt.mean(dim=1, keepdim=True)      # [B*T, 1, 768]
        mean_res = res_prompt.mean(dim=1, keepdim=True)    # [B*T, 1, 768]

        visual_prompt = torch.cat((mean_mv, mean_res), dim=1)   # [B*T, 2, 768]

        mean_mv_flat = mean_mv.squeeze(1)   # [B*T, 768]
        mean_res_flat = mean_res.squeeze(1) # [B*T, 768]
        dyn_feat = torch.cat([mean_mv_flat, mean_res_flat], dim=-1)  # [B*T, 1536]

        d_bt = self.dynamic_proj(dyn_feat)  # [B*T, 512]

        bt = d_bt.shape[0]
        b = bt // 16
        d_bt = d_bt.view(b, 16, -1)   # [B, T, 512]
        d = d_bt.mean(dim=1).mean(dim=0)             # [512]
        expert_prompts = []
        expert_ctxs = []
        for i in range(self.num_prompt_experts):
            wi_d = self.dynamic_heads[i](d).unsqueeze(0).expand(self.n_ctx, -1)
            ctx_i = self.ctx + self.alpha_text * self.delta[i] + self.beta_text * wi_d
            expert_ctxs.append(ctx_i)
            ctx_i_expanded = ctx_i.unsqueeze(0).expand(self.n_cls, -1, -1)
            prompts_i = self.construct_prompts(ctx_i_expanded, prefix, suffix)
            expert_prompts.append(prompts_i)
        

        visual_deep_prompts = []
        text_deep_prompts = []
      
        for index, layer in enumerate(self.compound_prompt_projections):
            mv_prompt, res_prompt,cross = self.sccp(mv_prompt,res_prompt)

            mean_mv = mv_prompt.mean(dim=1, keepdim=True)
            mean_res = res_prompt.mean(dim=1, keepdim=True)
            
            # 拼接形成视觉提示
            visual_prompts = torch.cat(( mean_mv, mean_res), dim=1)  # [B, 4, D]
            visual_deep_prompts.append(visual_prompts)
            text_deep_temp = layer(visual_prompts)
            bt,n,c=text_deep_temp.shape
            text_deep_temp = rearrange(text_deep_temp, '(b t) n c ->  n c t b',t = 16)
            text_deep_temp_pooling=F.avg_pool2d(text_deep_temp, kernel_size=(16, bt//16), stride=(16, bt//16))
            pooled_tensor = text_deep_temp_pooling.squeeze(-2).squeeze(-1)
            text_deep_prompts.append(pooled_tensor)
        
        return {
                "expert_prompts": expert_prompts,        # list of 6, each [n_cls, 77, 512]
                "shared_ctx": visual_prompt,          # 先保持兼容
                "text_deep_prompts": text_deep_prompts,  # 先保持兼容
                "visual_deep_prompts": visual_deep_prompts,
                "cross_prompts": cross_prompts,
                "orth_loss": self.orth_loss(),
            }

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
