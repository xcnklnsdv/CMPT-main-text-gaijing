# import os.path as osp
# from collections import OrderedDict
# import math
# import copy
# import torch
# import torch.nn as nn
# from torch.nn import functional as F
# from clip import clip
# from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
# _tokenizer = _Tokenizer()

# class MmAPPromptLearner(nn.Module):
#     def __init__(self, cfg,classnames, clip_model, m=2, n=256):
#         super().__init__()
#         n_cls = len(classnames)
#         n_ctx = cfg.prompt.n_ctx
#         ctx_init = cfg.prompt.ctx_init
#         dtype = clip_model.dtype
#         ctx_dim = clip_model.ln_final.weight.shape[0]
        
#         # Default is 1, which is compound shallow prompting

#         self.compound_prompts_depth = cfg.prompt.prompt_depth   # max=12, but will create 11 such shared prompts
#         # assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"
#         if ctx_init and (n_ctx) <= 4:
#             # use given words to initialize context vectors
#             ctx_init = ctx_init.replace("_", " ")
#             n_ctx = n_ctx
#             prompt = clip.tokenize(ctx_init)
#             with torch.no_grad():
#                 embedding = clip_model.token_embedding(prompt).type(dtype)
#             ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
#             prompt_prefix = ctx_init
#         else:
#             # random initialization
#             ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
#             nn.init.normal_(ctx_vectors, std=0.02)
#             prompt_prefix = " ".join(["X"] * n_ctx)
#         print('MmAp design: Multi-modal Prompt Learning')
#         print(f'Initial context: "{prompt_prefix}"')
#         print(f"Number of MaPLe context words (tokens): {n_ctx}")
#         # These below, related to the shallow prompts
#         # Linear layer so that the tokens will project to 512 and will be initialized from 768
#         self.proj = nn.Linear(ctx_dim, 768)

#         self.ctx = nn.Parameter(ctx_vectors)
#         # These below parameters related to the shared prompts
#         # Define the compound prompts for the deeper layers

#         # Minimum can be 1, which defaults to shallow MaPLe
#         # compound prompts ps
#         #########################################################################
#         self.m = m
#         self.n = n
#         self.P_s = nn.Parameter(torch.empty(m, n, dtype=dtype))
        
        
#         nn.init.normal_(self.P_s, std=0.02)
#         # 文本侧缩放矩阵
#         self.M_l = nn.ParameterList([nn.Parameter(torch.randn(n_ctx // m, 512 // n)* 0.02)
#                                                       for _ in range(self.compound_prompts_depth-1 )])
#          # 视觉侧缩放矩阵
#         self.M_v = nn.ParameterList([nn.Parameter(torch.randn(n_ctx // m, 768 // n)* 0.02)
#                                                       for _ in range(self.compound_prompts_depth-1 )])
        
        
        
#         ############################################################################################
       
#         classnames = [name.replace("_", " ") for i,name in classnames]
#         name_lens = [len(_tokenizer.encode(name)) for name in classnames]
#         prompts = [prompt_prefix + " " + name + "." for name in classnames]
#         tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
#         with torch.no_grad():
#             embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

#         # These token vectors will be saved when in save_model(),
#         # but they should be ignored in load_model() as we want to use
#         # those computed using the current class names
#         self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
#         self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

#         self.n_cls = n_cls
#         self.n_ctx = n_ctx
#         self.tokenized_prompts = tokenized_prompts  # torch.Tensor
#         self.name_lens = name_lens
        
#     def kronecker_product(self, M, P_s):
#         """计算Kronecker积生成提示"""
#         return torch.einsum('ij,kl->ikjl', M, P_s).reshape(-1, P_s.shape[1] * M.shape[1])

    
#     def construct_prompts(self, ctx, prefix, suffix, label=None):
#         # dim0 is either batch_size (during training) or n_cls (during testing)
#         # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
#         # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
#         # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

#         if label is not None:
#             prefix = prefix[label]
#             suffix = suffix[label]

#         prompts = torch.cat(
#             [
#                 prefix,  # (dim0, 1, dim)
#                 ctx,  # (dim0, n_ctx, dim)
#                 suffix,  # (dim0, *, dim)
#             ],
#             dim=1,
#         )

#         return prompts

#     def forward(self,prompt_input=False):
#         #  # 文本提示
#         # P_l = self.kronecker_product(self.M_l, self.P_s)  # [b, d_l]
#         # # 视觉提示
#         # P_v = self.kronecker_product(self.M_v, self.P_s)  # [b, d_v]
#         ctx = self.ctx
        
#         if ctx.dim() == 2:
#             ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

#         prefix = self.token_prefix
#         suffix = self.token_suffix
#         prompts = self.construct_prompts(ctx, prefix, suffix)

#         # # Before returning, need to transform
#         # # prompts to 768 for the visual side
#         # prompts = self.kronecker_product(self.M_l[0], self.P_s)  # [b, d_l]
#         # v_prompts = self.kronecker_product(self.M_v[0], self.P_s)  # [b, d_v]
#         text_deep_prompts = []
#         visual_deep_prompts = []
#         for index in range(self.compound_prompts_depth-1):
#             text_deep_prompts.append(self.kronecker_product(self.M_l[index], self.P_s))
#             visual_deep_prompts.append(self.kronecker_product(self.M_v[index], self.P_s))
       
#         # print(len(text_deep_prompts))
#         # print(len(visual_deep_prompts)) #torch.Size([101, 77, 768])
#         # print(v.shape)
#         # Now the other way around
#         # We will project the textual prompts from 512 to 768
#         # print(f'prompts{prompts.shape}text_deep_prompts{text_deep_prompts[0].shape}visual_deep_prompts{visual_deep_prompts[0].shape}')
#         # promptstorch.Size([101, 77, 512])text_deep_promptstorch.Size([4, 512])visual_deep_promptstorch.Size([4, 768])
#         return prompts, self.proj(self.ctx), text_deep_prompts, visual_deep_prompts 
import os.path as osp
from collections import OrderedDict
import math
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

class MmAPPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, m=2, n=256):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.prompt.n_ctx
        ctx_init = cfg.prompt.ctx_init
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        
        self.compound_prompts_depth = cfg.prompt.prompt_depth
        self.m = m
        self.n = n
        self.ctx_dim = ctx_dim
        self.dtype = dtype
        
        # 初始化上下文向量
        if ctx_init and n_ctx <= 4:
            ctx_vectors = self._init_ctx_from_words(ctx_init, n_ctx, clip_model, dtype)
            prompt_prefix = ctx_init
        else:
            ctx_vectors = self._init_random_ctx(n_ctx, ctx_dim, dtype)
            prompt_prefix = " ".join(["X"] * n_ctx)
        
        print('MmAp design: Multi-modal Prompt Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of MaPLe context words (tokens): {n_ctx}")
        
        # 定义投影层
        self.proj = nn.Linear(ctx_dim, 768)
        
        # 定义共享提示
        self.P_s = nn.Parameter(torch.empty(m, n, dtype=dtype))
        nn.init.normal_(self.P_s, std=0.02)
        
        # 定义文本和视觉缩放矩阵
        self.M_l = nn.ParameterList([nn.Parameter(torch.randn(n_ctx // m, 512 // n) * 0.02)
                                     for _ in range(self.compound_prompts_depth - 1)])
        self.M_v = nn.ParameterList([nn.Parameter(torch.randn(n_ctx // m, 768 // n) * 0.02)
                                     for _ in range(self.compound_prompts_depth - 1)])
        
        # 处理类别名称
        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        
        # 保存提示前缀和后缀
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        
        # 将上下文向量作为参数
        self.ctx = nn.Parameter(ctx_vectors)
    
    def _init_ctx_from_words(self, ctx_init, n_ctx, clip_model, dtype):
        """从给定的单词初始化上下文向量"""
        ctx_init = ctx_init.replace("_", " ")
        prompt = clip.tokenize(ctx_init)
        with torch.no_grad():
            embedding = clip_model.token_embedding(prompt).type(dtype)
        return embedding[0, 1:1 + n_ctx, :]
    
    def _init_random_ctx(self, n_ctx, ctx_dim, dtype):
        """随机初始化上下文向量"""
        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        return ctx_vectors
    
    def kronecker_product(self, M, P_s):
        """计算Kronecker积生成提示"""
        return torch.einsum('ij,kl->ikjl', M, P_s).reshape(-1, P_s.shape[1] * M.shape[1])
    
    def construct_prompts(self, ctx, prefix, suffix, label=None):
        """构造提示"""
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]
        
        prompts = torch.cat([
            prefix,
            ctx,
            suffix,
        ], dim=1)
        
        return prompts
    
    def forward(self, prompt_input=False):
        """前向传播"""
        ctx = self.ctx
        
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        
        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)
        
        # 生成深度提示
        text_deep_prompts = []
        visual_deep_prompts = []
        for index in range(self.compound_prompts_depth - 1):
            text_deep_prompts.append(self.kronecker_product(self.M_l[index], self.P_s))
            visual_deep_prompts.append(self.kronecker_product(self.M_v[index], self.P_s))
        
        # 投影上下文向量
        proj_ctx = self.proj(self.ctx)
        
        return prompts, proj_ctx, text_deep_prompts, visual_deep_prompts