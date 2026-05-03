import os
import sys
import time
import argparse

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.cuda.amp import GradScaler
import torchvision
import numpy as np
from clip.model_maple import PatchEmbedding, PatchEmbed
from utils.utils import init_distributed_mode, epoch_saving, best_saving, AverageMeter, reduce_tensor, accuracy, create_logits, gen_label, gather_labels
from utils.logger import setup_logger
import clip
# 添加以下导入
from thop import profile, clever_format
import math
from fvcore.nn import FlopCountAnalysis, flop_count_table
from pathlib import Path
import yaml
import pprint
from dotmap import DotMap

import datetime
import shutil
from contextlib import suppress

from modules.maple import MultiModalPromptLearner
from modules.Mmap import MmAPPromptLearner
from modules.compress import MultiModalCompressPromptLearner
from modules.video_clip import video_header
from utils.NCELoss import NCELoss, DualLoss
from utils.Augmentation import get_augmentation
from utils.solver import _optimizer, _lr_scheduler
from modules.text_prompt import text_prompt
from Coviar.transforms import get_compress_augmentation, GroupCenterCrop, GroupScale

# 添加以下导入
import thop
import logging
from contextlib import nullcontext


def count_parameters(model, prompt_learner=None, video_head=None, patch_embed_mv=None, patch_embed_res=None, patch_embed_mv_1=None, patch_embed_res_1=None):
    """
    计算模型的总参数量和可训练参数量
    """
    # 计算主模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 计算其他组件参数
    components = [prompt_learner, video_head, patch_embed_mv, patch_embed_res, patch_embed_mv_1, patch_embed_res_1]
    for component in components:
        if component is not None:
            total_params += sum(p.numel() for p in component.parameters())
            trainable_params += sum(p.numel() for p in component.parameters() if p.requires_grad)
    
    # 计算模型大小(MB)
    model_size = total_params * 4 / (1024 * 1024)  # 假设每个参数是4字节的float32
    
    return total_params, trainable_params, model_size

def calculate_gflops(model, prompt_learner, video_head, patch_embed_mv, patch_embed_res, config):
    """
    估计模型的GFLOPs，考虑视频数据的时间维度，并确保设备一致性
    """
    # 使用thop的profile函数来计算FLOPs
    try:
        logger = logging.getLogger('BIKE')
        
        # 获取模块的非并行版本
        if isinstance(model, DistributedDataParallel):
            model = model.module
        if isinstance(prompt_learner, DistributedDataParallel):
            prompt_learner = prompt_learner.module
        if isinstance(video_head, DistributedDataParallel):
            video_head = video_head.module
        if isinstance(patch_embed_mv, DistributedDataParallel):
            patch_embed_mv = patch_embed_mv.module
        if isinstance(patch_embed_res, DistributedDataParallel):
            patch_embed_res = patch_embed_res.module
        
        # 确保所有模型都在同一设备上（这里选择CPU）
        device = 'cpu'
        model = model.to(device)
        prompt_learner = prompt_learner.to(device)
        video_head = video_head.to(device)
        patch_embed_mv = patch_embed_mv.to(device)
        patch_embed_res = patch_embed_res.to(device)

        # 定义适合视频数据的输入尺寸
        batch_size = 1
        time_steps = config.data.num_segments  # 从配置中获取时间段数量
        height = width = config.data.input_size  # 从配置中获取输入尺寸
        
        # 创建示例输入 - 注意是在CPU上
        dummy_iframe = torch.randn(batch_size, time_steps, 3, height, width, device=device)
        dummy_res = torch.randn(batch_size, time_steps, 3, height, width, device=device)
        dummy_mv = torch.randn(batch_size, time_steps, 2, height, width, device=device)
        
        # 重塑为模型处理所需的形式 [B*T, C, H, W]
        b, t, c, h, w = dummy_iframe.shape
        dummy_iframe_reshaped = dummy_iframe.reshape(-1, c, h, w)
        dummy_res_reshaped = dummy_res.reshape(-1, 3, h, w)
        dummy_mv_reshaped = dummy_mv.reshape(-1, 2, h, w)
        
        # 估计各组件的FLOPs
        logger.info(f"计算组件FLOPs (设备: {device})...")
        
        # 1. 计算patch embedding的FLOPs
        macs_mv, params_mv = profile(patch_embed_mv, inputs=(dummy_mv_reshaped,), verbose=False)
        macs_res, params_res = profile(patch_embed_res, inputs=(dummy_res_reshaped,), verbose=False)
        
        logger.info(f"MV Patch Embed - MACs: {macs_mv/1e9:.4f}G, Params: {params_mv/1e6:.4f}M")
        logger.info(f"Res Patch Embed - MACs: {macs_res/1e9:.4f}G, Params: {params_res/1e6:.4f}M")
        
        # 2. 模拟prompt_learner输入
        with torch.no_grad():
            res_prompts = patch_embed_res(dummy_res_reshaped)
            mv_prompts = patch_embed_mv(dummy_mv_reshaped)
        
        # 3. 计算prompt_learner的FLOPs
        macs_prompt, params_prompt = profile(prompt_learner, inputs=(mv_prompts, res_prompts), verbose=False)
        logger.info(f"Prompt Learner - MACs: {macs_prompt/1e9:.4f}G, Params: {params_prompt/1e6:.4f}M")
        
        # 4. 模拟CLIP模型输入 - 使用估计值，因为完整模型太复杂
        # 基于ViT-B/16的估计，每帧约4GMAC
        macs_clip = batch_size * time_steps * 4.0e9
        logger.info(f"CLIP模型 - MACs(估计): {macs_clip/1e9:.4f}G")
        
        # 5. 估计video_head的FLOPs - 使用简化的估计
        feature_dim = 512  # 假设特征维度
        macs_video_head = batch_size * time_steps * feature_dim * 51 * 2  # 简化的矩阵乘法估计
        logger.info(f"Video Head - MACs(估计): {macs_video_head/1e9:.4f}G")
        
        # 总MACs
        total_macs = macs_mv + macs_res + macs_prompt + macs_clip + macs_video_head
        
        # 转换为GFLOPs (假设1个MAC = 2个FLOPs)
        total_gflops = total_macs * 2 / 1e9
        mv_gflops = macs_mv * 2 / 1e9
        res_gflops = macs_res * 2 / 1e9
        prompt_gflops = macs_prompt * 2 / 1e9
        clip_gflops = macs_clip * 2 / 1e9
        video_head_gflops = macs_video_head * 2 / 1e9
        
        logger.info(f"总GFLOPs: {total_gflops:.4f}")
        
        # 将模型移回原始设备（如果需要）
        if torch.cuda.is_available():
            model = model.cuda()
            prompt_learner = prompt_learner.cuda()
            video_head = video_head.cuda()
            patch_embed_mv = patch_embed_mv.cuda()
            patch_embed_res = patch_embed_res.cuda()
        
        return total_gflops, mv_gflops, res_gflops, prompt_gflops, clip_gflops, video_head_gflops
            
    except Exception as e:
        logging.getLogger('BIKE').info(f"计算GFLOPs时出错: {str(e)}")
        logging.getLogger('BIKE').info(f"错误位置: {e.__traceback__.tb_frame.f_code.co_filename}:{e.__traceback__.tb_lineno}")
        return None, None, None, None, None, None
    
class AllGather(torch.autograd.Function):
    """An autograd function that performs allgather on a tensor."""

    @staticmethod
    def forward(ctx, tensor):
        output = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        torch.distributed.all_gather(output, tensor)
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        return torch.cat(output, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            grad_output[ctx.batch_size * ctx.rank : ctx.batch_size * (ctx.rank + 1)],
            None,
        )

allgather = AllGather.apply

def update_dict(dict):
    new_dict = {}
    for k, v in dict.items():
        new_dict[k.replace('module.', '')] = v
    return new_dict

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', type=str, default='clip.yaml', help='global config file')
    parser.add_argument('--log_time', default='001')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')                        
    parser.add_argument("--local_rank", type=int,
                        help='local rank for DistributedDataParallel')
    parser.add_argument(
        "--precision",
        choices=["amp", "fp16", "fp32"],
        default="amp",
        help="Floating point precition."
    )                        
    args = parser.parse_args()
    return args



def main(args):
    global best_prec1
    """ Training Program """
    init_distributed_mode(args)
    if args.distributed:
        print('[INFO] turn on distributed train', flush=True)
    else:
        print('[INFO] turn off distributed train', flush=True)

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    working_dir = os.path.join(config['data']['output_path'], config['data']['dataset'], config['network']['arch'] , args.log_time)


    if dist.get_rank() == 0:
        Path(working_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, working_dir)
        shutil.copy('train_maple.py', working_dir)
        shutil.copy('clip/model_maple.py', working_dir)
        shutil.copy('datasets/video.py', working_dir)


    # build logger, print env and config
    logger = setup_logger(output=working_dir,
                          distributed_rank=dist.get_rank(),
                          name=f'BIKE')
    logger.info("------------------------------------")
    logger.info("Environment Versions:")
    logger.info("- Python: {}".format(sys.version))
    logger.info("- PyTorch: {}".format(torch.__version__))
    logger.info("- TorchVison: {}".format(torchvision.__version__))
    logger.info("------------------------------------")
    pp = pprint.PrettyPrinter(indent=4)
    logger.info(pp.pformat(config))
    logger.info("------------------------------------")
    logger.info("storing name: {}".format(working_dir))



    config = DotMap(config)

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
        cudnn.benchmark = True

    # fix the seed for reproducibility
    seed = config.seed + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    # 确保所有操作都是确定性的
    # torch.set_deterministic(True)

    # get fp16 model and weight
    model, clip_state_dict = clip.load(
        config.network.arch,
        device='cpu',jit=False,
        internal_modeling=config.network.tm,
        T=config.data.num_segments,
        dropout=config.network.drop_out,
        emb_dropout=config.network.emb_dropout,
        pretrain=config.network.init,
        joint_st = config.network.joint_st) # Must set jit=False for training  ViT-B/32
        
    # 获取VisualTransformer的配置参数
    vision_width = model.visual.width if hasattr(model.visual, 'width') else model.visual.conv1.weight.shape[0]
    patch_size = model.visual.conv1.weight.shape[2]  # 假设是方形patch
    input_resolution = model.visual.input_resolution

    # 创建两个PatchEmbedding实例，分别用于2通道和3通道输入
    patch_embed_mv_1 = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=2,
        emb_dropout=0.1  # 可以根据需要调整
    )

    patch_embed_res_1 = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=3,
        emb_dropout=0.1
    )

    patch_embed_mv = PatchEmbed(img_size=224, patch_size=16, in_chans=2, embed_dim=768
    )

    patch_embed_res = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=768
    )

    # 从CLIP模型加载权重
    # patch_embed_mv.load_clip_visual_weights(model, mode='average')
    # patch_embed_res.load_clip_visual_weights(model)

    
    if config.data.modality in ['mv', 'residual', 'iframe']:
        transform_train = get_compress_augmentation(True, config)
        transform_val = get_compress_augmentation(False, config)
        torchvision.transforms.Compose([
            GroupScale(int(config.data.input_size * 256 // 224)),
            GroupCenterCrop(config.data.input_size),
                ])
    else:
        transform_train = get_augmentation(True, config)
        transform_val = get_augmentation(False, config)



    logger.info('train transforms: {}'.format(transform_train.transforms))
    logger.info('val transforms: {}'.format(transform_val.transforms))


    video_head = video_header(
        config.network.sim_header,
        config.network.interaction,
        clip_state_dict)

    if args.precision == "amp" or args.precision == "fp32":
        model = model.float()

    if config.data.dataset == 'charades':
        from datasets.charades import Video_dataset
        train_data = Video_dataset(
            config.data.train_root, config.data.train_list,
            config.data.label_list, num_segments=config.data.num_segments,
            modality=config.data.modality,
            image_tmpl=config.data.image_tmpl, random_shift=config.data.random_shift,
            transform=transform_train, dense_sample=config.data.dense,
            fps=config.data.fps)
        val_data = Video_dataset(
            config.data.val_root, config.data.val_list, config.data.label_list,
            random_shift=False, num_segments=config.data.num_segments,
            modality=config.data.modality,
            image_tmpl=config.data.image_tmpl,
            transform=transform_val, test_mode=True, dense_sample=config.data.dense)            
    else:
        from datasets.video import Video_dataset
        train_data_i = Video_dataset(
            config.data.train_root, config.data.train_list,
            config.data.label_list, num_segments=config.data.num_segments,
            modality=config.data.modality,
            image_tmpl=config.data.image_tmpl, random_shift=config.data.random_shift,
            transform=transform_train, dense_sample=config.data.dense)
        val_data_i = Video_dataset(
            config.data.val_root, config.data.val_list, config.data.label_list,
            random_shift=False, num_segments=config.data.num_segments,
            modality=config.data.modality,
            image_tmpl=config.data.image_tmpl,
            transform=transform_val, dense_sample=config.data.dense) 
        train_data_r = Video_dataset(
            config.data.train_root, config.data.train_list,
            config.data.label_list, num_segments=config.data.num_segments,
            modality="residual",
            image_tmpl=config.data.image_tmpl, random_shift=config.data.random_shift,
            transform=transform_train, dense_sample=config.data.dense)
        val_data_r = Video_dataset(
            config.data.val_root, config.data.val_list, config.data.label_list,
            random_shift=False, num_segments=config.data.num_segments,
            modality="residual",
            image_tmpl=config.data.image_tmpl,
            transform=transform_val, dense_sample=config.data.dense) 
        train_data_m = Video_dataset(
            config.data.train_root, config.data.train_list,
            config.data.label_list, num_segments=config.data.num_segments,
            modality="mv",
            image_tmpl=config.data.image_tmpl, random_shift=config.data.random_shift,
            transform=transform_train, dense_sample=config.data.dense)
        val_data_m = Video_dataset(
            config.data.val_root, config.data.val_list, config.data.label_list,
            random_shift=False, num_segments=config.data.num_segments,
            modality="mv",
            image_tmpl=config.data.image_tmpl,
            transform=transform_val, dense_sample=config.data.dense)            

    ################ Few shot data for training ###########
    if config.data.shot:
        cls_dict = {}
        for item  in train_data_i.video_list:
            if item.label not in cls_dict:
                cls_dict[item.label] = [item]
            else:
                cls_dict[item.label].append(item)
        import random
        select_vids = []
        K = config.data.shot
        for category, v in cls_dict.items():
            slice = random.sample(v, K)
            select_vids.extend(slice)
        n_repeat = len(train_data_i.video_list) // len(select_vids)
        train_data_i.video_list = select_vids * n_repeat
        # print('########### number of videos: {} #########'.format(len(select_vids)))
    ########################################################


    train_sampler_i = torch.utils.data.distributed.DistributedSampler(train_data_i)                       
    train_loader_i = DataLoader(train_data_i,
        batch_size=config.data.batch_size, num_workers=config.data.workers,
        sampler=train_sampler_i, drop_last=True)

    val_sampler_i = torch.utils.data.distributed.DistributedSampler(val_data_i, shuffle=False)
    val_loader_i = DataLoader(val_data_i,
        batch_size=config.data.batch_size,num_workers=config.data.workers,
        sampler=val_sampler_i, drop_last=False)
    
    train_sampler_r = torch.utils.data.distributed.DistributedSampler(train_data_r)                       
    train_loader_r = DataLoader(train_data_r,
        batch_size=config.data.batch_size, num_workers=config.data.workers,
        sampler=train_sampler_r, drop_last=True)

    val_sampler_r = torch.utils.data.distributed.DistributedSampler(val_data_r, shuffle=False)
    val_loader_r = DataLoader(val_data_r,
        batch_size=config.data.batch_size,num_workers=config.data.workers,
        sampler=val_sampler_r, drop_last=False)
    
    train_sampler_m = torch.utils.data.distributed.DistributedSampler(train_data_m)                       
    train_loader_m = DataLoader(train_data_m,
        batch_size=config.data.batch_size, num_workers=config.data.workers,
        sampler=train_sampler_m, drop_last=True)

    val_sampler_m = torch.utils.data.distributed.DistributedSampler(val_data_m, shuffle=False)
    val_loader_m = DataLoader(val_data_m,
        batch_size=config.data.batch_size,num_workers=config.data.workers,
        sampler=val_sampler_m, drop_last=False)

    loss_type = config.solver.loss_type
    if loss_type == 'NCE':
        criterion = NCELoss()
    elif loss_type == 'DS':
        criterion = DualLoss()
    else:
        raise NotImplementedError

    start_epoch = config.solver.start_epoch
    
    if config.pretrain:
        if os.path.isfile(config.pretrain):
            logger.info("=> loading checkpoint '{}'".format(config.pretrain))
            checkpoint = torch.load(config.pretrain, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'],strict=False)
            video_head.load_state_dict(checkpoint['fusion_model_state_dict'])
            del checkpoint
        else:
            logger.info("=> no checkpoint found at '{}'".format(config.resume))
    
    if config.resume:
        if os.path.isfile(config.resume):
            logger.info("=> loading checkpoint '{}'".format(config.resume))
            checkpoint = torch.load(config.resume, map_location='cpu')
            model.load_state_dict(update_dict(checkpoint['model_state_dict']))
            video_head.load_state_dict(update_dict(checkpoint['fusion_model_state_dict']))
            start_epoch = checkpoint['epoch'] + 1
            logger.info("=> loaded checkpoint '{}' (epoch {})"
                   .format(config.evaluate, checkpoint['epoch']))
            del checkpoint
        else:
            logger.info("=> no checkpoint found at '{}'".format(config.pretrain))
    # prompt_learner = MultiModalPromptLearner(config,train_data_i.classes, model)
    # prompt_learner = MmAPPromptLearner(config,train_data_i.classes, model)
    prompt_learner = MultiModalCompressPromptLearner(config,train_data_i.classes, model)
    # classes = text_prompt(train_data)
    n_class = len(train_data_i.classes)

    if config.network.fix_text:
        for name, param in model.named_parameters():
            if "visual" not in name and "logit_scale" not in name:
                param.requires_grad_(False)
  
    if config.network.fix_video:
        for name, param in model.named_parameters():
            if "visual" in name:
                param.requires_grad_(False)
    
    # 计算并输出模型参数统计信息
    if dist.get_rank() == 0:  # 只在主节点上计算和打印
        logger.info("========== 模型参数统计 ==========")
        total_params, trainable_params, model_size = count_parameters(
            model, prompt_learner, video_head, patch_embed_mv, patch_embed_res,
            patch_embed_mv_1, patch_embed_res_1
        )
        
        # 转换为更可读的格式
        total_params_m = total_params / 1e6
        trainable_params_m = trainable_params / 1e6
        
        logger.info(f"模型总参数量: {total_params:,} ({total_params_m:.2f}M)")
        logger.info(f"可训练参数量: {trainable_params:,} ({trainable_params_m:.2f}M)")
        logger.info(f"模型大小: {model_size:.2f} MB")
        logger.info(f"可训练参数比例: {trainable_params/total_params*100:.2f}%")
        
        # 尝试计算GFLOPs
        logger.info("计算模型GFLOPs...")
        try:
            # 导入必要的库
            import thop
            
            # 确保n_class已定义
            n_class = len(train_data_i.classes)
            
            total_gflops, mv_gflops, res_gflops, prompt_gflops, clip_gflops, video_head_gflops = calculate_gflops(
                model, prompt_learner, video_head, 
                patch_embed_mv, patch_embed_res, config
            )
            
            if total_gflops is not None:
                logger.info(f"模型总GFLOPs (估计值): {total_gflops:.4f}")
                logger.info(f"  - MV嵌入GFLOPs: {mv_gflops:.4f}")
                logger.info(f"  - Res嵌入GFLOPs: {res_gflops:.4f}")
                logger.info(f"  - Prompt处理GFLOPs: {prompt_gflops:.4f}")
                logger.info(f"  - CLIP模型GFLOPs: {clip_gflops:.4f}")
                logger.info(f"  - Video Head GFLOPs: {video_head_gflops:.4f}")
                
                # 更新模型统计文件中的GFLOPs信息
                with open(os.path.join(working_dir, "model_stats.txt"), "a") as f:
                    f.write("\n--- GFLOPs统计 (估计值) ---\n")
                    f.write(f"模型总GFLOPs: {total_gflops:.4f}\n")
                    f.write(f"  - MV嵌入GFLOPs: {mv_gflops:.4f}\n")
                    f.write(f"  - Res嵌入GFLOPs: {res_gflops:.4f}\n")
                    f.write(f"  - Prompt处理GFLOPs: {prompt_gflops:.4f}\n")
                    f.write(f"  - CLIP模型GFLOPs: {clip_gflops:.4f}\n")
                    f.write(f"  - Video Head GFLOPs: {video_head_gflops:.4f}\n")
        except ImportError:
            logger.info("无法计算GFLOPs：请安装thop库 (pip install thop)")
        except Exception as e:
            logger.info(f"计算GFLOPs时出错: {str(e)}")
        
        logger.info("===================================")
        
        # 创建参数统计文件
        with open(os.path.join(working_dir, "model_stats.txt"), "w") as f:
            f.write("========== 模型参数统计 ==========\n")
            f.write(f"模型总参数量: {total_params:,} ({total_params_m:.2f}M)\n")
            f.write(f"可训练参数量: {trainable_params:,} ({trainable_params_m:.2f}M)\n")
            f.write(f"模型大小: {model_size:.2f} MB\n")
            f.write(f"可训练参数比例: {trainable_params/total_params*100:.2f}%\n")
            
            f.write("\n--- 详细参数分布 ---\n")
            # 主模型参数
            model_total = sum(p.numel() for p in model.parameters())
            model_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            f.write(f"CLIP模型: 总计 {model_total:,}，可训练 {model_trainable:,} ({model_trainable/model_total*100:.2f}%)\n")
            
            # Prompt Learner参数
            prompt_total = sum(p.numel() for p in prompt_learner.parameters())
            prompt_trainable = sum(p.numel() for p in prompt_learner.parameters() if p.requires_grad)
            f.write(f"Prompt Learner: 总计 {prompt_total:,}，可训练 {prompt_trainable:,} ({prompt_trainable/prompt_total*100:.2f}%)\n")
            
            # Video Head参数
            video_head_total = sum(p.numel() for p in video_head.parameters())
            video_head_trainable = sum(p.numel() for p in video_head.parameters() if p.requires_grad)
            f.write(f"Video Head: 总计 {video_head_total:,}，可训练 {video_head_trainable:,} ({video_head_trainable/video_head_total*100:.2f}%)\n")
            
            # Patch Embed参数
            components = [
                ("MV Patch Embed", patch_embed_mv),
                ("Res Patch Embed", patch_embed_res),
                ("MV Patch Embed 1", patch_embed_mv_1),
                ("Res Patch Embed 1", patch_embed_res_1)
            ]
            
            for name, component in components:
                if component is not None:
                    total = sum(p.numel() for p in component.parameters())
                    trainable = sum(p.numel() for p in component.parameters() if p.requires_grad)
                    f.write(f"{name}: 总计 {total:,}，可训练 {trainable:,} ({trainable/total*100:.2f}%)\n")
            
            if 'total_gflops' in locals() and total_gflops:
                f.write("\n--- GFLOPs统计 (估计值) ---\n")
                f.write(f"模型总GFLOPs: {total_gflops:.4f}\n")
                f.write(f"  - MV嵌入GFLOPs: {mv_gflops:.4f}\n")
                f.write(f"  - Res嵌入GFLOPs: {res_gflops:.4f}\n")
                f.write(f"  - Prompt处理GFLOPs: {prompt_gflops:.4f}\n")
                f.write(f"  - 其他组件GFLOPs: {total_gflops-mv_gflops-res_gflops-prompt_gflops:.4f}\n")
            
            # 在文件中记录每层可训练的参数
            f.write("\n--- 可训练层详情 ---\n")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    f.write(f"模型层: {name}, 形状: {param.shape}, 参数量: {param.numel():,}\n")
            
            for name, param in prompt_learner.named_parameters():
                if param.requires_grad:
                    f.write(f"Prompt层: {name}, 形状: {param.shape}, 参数量: {param.numel():,}\n")
            
            for name, param in video_head.named_parameters():
                if param.requires_grad:
                    f.write(f"Video Head层: {name}, 形状: {param.shape}, 参数量: {param.numel():,}\n")


    optimizer = _optimizer(config, model, video_head)
    lr_scheduler = _lr_scheduler(config, optimizer)
 
    if args.distributed:
        model = DistributedDataParallel(model.cuda(), device_ids=[args.gpu])
        prompt_learner = DistributedDataParallel(
            prompt_learner.cuda(),
            device_ids=[args.gpu]
        )
        patch_embed_mv = DistributedDataParallel(patch_embed_mv.cuda(), device_ids=[args.gpu])
        patch_embed_res = DistributedDataParallel(patch_embed_res.cuda(), device_ids=[args.gpu])
        patch_embed_res_1 = DistributedDataParallel(patch_embed_res_1.cuda(), device_ids=[args.gpu])
        patch_embed_mv_1 = DistributedDataParallel(patch_embed_mv_1.cuda(), device_ids=[args.gpu])
        if config.network.sim_header == "None" and config.network.interaction in ['DP', 'VCS']:
            video_head_nomodule = video_head
        else:
            video_head = DistributedDataParallel(video_head.cuda(), device_ids=[args.gpu])
            video_head_nomodule = video_head.module
        

    scaler = GradScaler() if args.precision == "amp" else None

    best_prec1 = 0.0
    if config.solver.evaluate:
        logger.info(("===========evaluate==========="))

        if config.data.dataset == 'charades':
            prec1, output_list, labels_list = validate_mAP(
                start_epoch,
                val_loader_i, prompt_learner, device,
                model, video_head, config, n_class, logger)
        else:
            prec1, output_list, labels_list = validate(
                start_epoch,patch_embed_mv, patch_embed_res,
                val_loader_i,val_loader_r,val_loader_m, prompt_learner, device,
                # val_loader_i,prompt_learner, device,
                model, video_head, config, n_class, logger)
        return

    #############
    save_score = True if config.data.select_topk_attributes else False
    #############

    for epoch in range(start_epoch, config.solver.epochs):
        if args.distributed:
            train_loader_i.sampler.set_epoch(epoch) 
            train_loader_r.sampler.set_epoch(epoch) 
            train_loader_m.sampler.set_epoch(epoch)        

        train(model, patch_embed_mv_1, patch_embed_res_1, patch_embed_mv, patch_embed_res, video_head, train_loader_i,train_loader_r,train_loader_m,optimizer, criterion, scaler,
              epoch, device, lr_scheduler, config, prompt_learner, logger)

        if (epoch+1) % config.logging.eval_freq == 0:
            if config.data.dataset == 'charades':
                prec1, output_list, labels_list = validate_mAP(epoch, val_loader_i, prompt_learner, device, model, video_head, config, n_class, logger)
            else:
                prec1, output_list, labels_list = validate(epoch, patch_embed_mv, patch_embed_res,val_loader_i,val_loader_r,val_loader_m, prompt_learner, device, model, video_head, config, n_class, logger, save_score)

            if dist.get_rank() == 0:
                is_best = prec1 > best_prec1
                best_prec1 = max(prec1, best_prec1)
                logger.info('Testing: {}/{}'.format(prec1,best_prec1))
                logger.info('Saving:')
                filename = "{}/last_model.pt".format(working_dir)

                epoch_saving(epoch, model.module, video_head_nomodule, optimizer, filename)
                if is_best:
                    best_saving(working_dir, epoch, model.module, video_head_nomodule, optimizer)
                    if save_score:
                        save_sims(output_list, labels_list)



def train(model, patch_embed_mv_1, patch_embed_res_1, patch_embed_mv, patch_embed_res, video_head, train_loader_i, train_loader_r, train_loader_m, optimizer, criterion, scaler, epoch, device, lr_scheduler, config, prompt_learner, logger):
    """ train a epoch """
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    model.train()
    video_head.train()
    prompt_learner.train()
    patch_embed_res.train()
    patch_embed_mv.train()
    patch_embed_res_1.train()
    patch_embed_mv_1.train()
    autocast = torch.cuda.amp.autocast if args.precision == 'amp' else suppress
    end = time.time()
    # for i,(images1,list_id) in enumerate(train_loader_i):
    i=0
    for (images1,list_id),(images2,list_id_r),(images3, list_id_m) in zip(train_loader_i,train_loader_r,train_loader_m):
        i = i+1
        if config.solver.type != 'monitor':
            if (i + 1) == 1 or (i + 1) % 10 == 0:
                lr_scheduler.step(epoch + i / len(train_loader_i))
        # lr_scheduler.step()

        data_time.update(time.time() - end)
        # b t3 h w
        # images = images.view((-1,config.data.num_segments,3)+images.size()[-2:])  # bt 3 h w
        
        b, t, c, h, w = images1.size()
        b2, t2, c2, h2, w2 = images2.size()
        b3, t3, c3, h3, w3 = images3.size()

        # 如果16实际上是深度，3是通道数
        images2 = images2.to(device).view(-1, c2, h2, w2)
        images3 = images3.to(device).view(-1, c3, h3, w3)
        res_prompts = patch_embed_res(images2)  # [B,N,D]
        # 位置编码
        
        # Dropout
        # res_prompts =  patch_embed_res(images2)
        mv_prompts =  patch_embed_mv(images3)

        images1 = images1.to(device).view(-1, c, h, w)
        # images= images.view(-1,c,h,w) # omit the Image.fromarray if the images already in PIL format, change this line to images=list_image if using preprocess inside the dataset class
        # images1 = images1.to(device).view(-1, c, h, w)
        # images2 = images2.to(device).view(-1, c2, h2, w2)
        # images3 = images3.to(device).view(-1, c3, h3, w3)
        
        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision,cross = prompt_learner(mv_prompts, res_prompts)
        
        tokenized_prompts = prompt_learner.module.tokenized_prompts # n_cls 77
        with autocast():
            if config.solver.loss_type in ['NCE', 'DS']:
                texts = tokenized_prompts[list_id]  # bs 77
                prompt = prompts[list_id]
                image_embedding, cls_embedding, text_embedding, logit_scale = model(images1,cross,texts, prompt,shared_ctx,deep_compound_prompts_vision,deep_compound_prompts_text,return_token=True)
                image_embedding = image_embedding.view(b,t,-1)
                # gather
                image_embedding = allgather(image_embedding)
                if text_embedding is not None:
                    text_embedding = allgather(text_embedding)
                cls_embedding = allgather(cls_embedding)     

                logits = logit_scale * video_head(image_embedding, text_embedding, cls_embedding)
                
                list_id = gather_labels(list_id.to(device))  # bs -> n_gpu * bs

                ground_truth = torch.tensor(gen_label(list_id),dtype=image_embedding.dtype,device=device)
                # gt = [bs bs]
                loss_imgs = criterion(logits, ground_truth)
                loss_texts = criterion(logits.T, ground_truth)
                loss = (loss_imgs + loss_texts)/2
            else:
                raise NotImplementedError

            # loss regularization
            loss = loss / config.solver.grad_accumulation_steps
    
        if scaler is not None:
            # back propagation
            scaler.scale(loss).backward()
            if (i + 1) % config.solver.grad_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()  # reset gradient
        else:
            # back propagation
            loss.backward()
            if (i + 1) % config.solver.grad_accumulation_steps == 0:
                optimizer.step()  # update param
                optimizer.zero_grad()  # reset gradient

        losses.update(loss.item(), logits.size(0))



        batch_time.update(time.time() - end)
        end = time.time()
        cur_iter = epoch * len(train_loader_i) + i
        max_iter = config.solver.epochs * len(train_loader_i)
        eta_sec = batch_time.avg * (max_iter - cur_iter + 1)
        eta_sec = str(datetime.timedelta(seconds=int(eta_sec)))

        if i % config.logging.print_freq == 0:
            logger.info(('Epoch: [{0}][{1}/{2}], lr: {lr:.2e}, eta: {3}\t'
                         'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                         'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                         'Loss {loss.val:.4f} ({loss.avg:.4f})'.format(
                             epoch, i, len(train_loader_i), eta_sec, batch_time=batch_time, data_time=data_time, loss=losses,
                             lr=optimizer.param_groups[-1]['lr'])))




def validate(epoch, patch_embed_mv, patch_embed_res,val_loader_i, val_loader_r,val_loader_m,prompt_learner, device, model, video_head, config, n_class, logger, return_sim=False):
    top1 = AverageMeter()
    top5 = AverageMeter()
    sims_list = []
    labels_list = []
    model.eval()
    video_head.eval()
    prompt_learner.eval()
    patch_embed_res.eval()
    patch_embed_mv.eval()
    with torch.no_grad():
        # prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision = prompt_learner(prompt_input=True)
        
        tokenized_prompts = prompt_learner.module.tokenized_prompts # n_cls 77
        text_inputs = tokenized_prompts.to(device)  # [n_cls, 77]
        
        # for i, (image1, class_id) in enumerate(val_loader_i):
        i=0
        for (image1,class_id),(image2,class_id_r),(image3, class_id_m) in zip(val_loader_i,val_loader_r,val_loader_m):
            i = i+1
            # image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            b, t, c, h, w = image1.size()
            b2, t2, c2, h2, w2 = image2.size()
            b3, t3, c3, h3, w3 = image3.size()
            class_id = class_id.to(device)
            image_input1 = image1.to(device).view(-1, c, h, w)
            image_input2 = image2.to(device).view(-1, c2, h2, w2)
            image_input3 = image3.to(device).view(-1, c3, h3, w3)
           
            res_prompts =  patch_embed_res(image_input2)
            mv_prompts =  patch_embed_mv(image_input3)
             
            prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision,cross = prompt_learner(mv_prompts, res_prompts)
            cls_feature, text_features = model.module.encode_text(prompts, text_inputs, deep_compound_prompts_text,return_token=True)  # [n_cls, feat_dim]
            image_features = model.module.encode_image(image_input1,cross,shared_ctx,deep_compound_prompts_vision).view(b, t, -1)
            similarity = video_head(image_features, text_features, cls_feature)

            similarity = similarity.view(b, -1, n_class).softmax(dim=-1)  # [bs, n_frames, n_cls]
            similarity = similarity.mean(dim=1, keepdim=False)  # [bs, n_cls]

            if return_sim:
                sims = allgather(similarity)
                labels = gather_labels(class_id)
                sims_list.append(sims)
                labels_list.append(labels)

            prec = accuracy(similarity, class_id, topk=(1, 5))
            prec1 = reduce_tensor(prec[0])
            prec5 = reduce_tensor(prec[1])

            top1.update(prec1.item(), class_id.size(0))
            top5.update(prec5.item(), class_id.size(0))

            if i % config.logging.print_freq == 0:
                logger.info(
                    ('Test: [{0}/{1}]\t'
                     'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                     'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                         i, len(val_loader_i), top1=top1, top5=top5)))
    logger.info(('Testing Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'
        .format(top1=top1, top5=top5)))
    if return_sim:
        return top1.avg, sims_list, labels_list
    else:
        return top1.avg, None, None

def validate_mAP(epoch, val_loader, classes, device, model, video_head, config, n_class, logger):
    mAP = AverageMeter()
    model.eval()
    video_head.eval()
    from torchnet import meter
    maper = meter.mAPMeter()
    sims_list = []
    labels_list = []

    with torch.no_grad():
        text_inputs = classes.to(device)  # [400, 77]
        cls_feature, text_features = model.module.encode_text(text_inputs, return_token=True)  # [400, 512]
        for i, (image, class_id) in enumerate(val_loader):
            image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            b, t, c, h, w = image.size()
            class_id = class_id.to(device)
            image_input = image.to(device).view(-1, c, h, w)
            image_features = model.module.encode_image(image_input).view(b, t, -1)
            similarity = video_head(image_features, text_features, cls_feature)

            similarity = similarity.view(b, -1, n_class).softmax(dim=-1)  # [bs, 16, 400]
            similarity = similarity.mean(dim=1, keepdim=False)  # [bs, 400]
            similarity = F.softmax(similarity, dim=1)
            output = allgather(similarity)
            labels = gather_labels(class_id)
            sims_list.append(output)
            labels_list.append(labels)

            maper.add(output, labels)
            mAP.update(maper.value().numpy(),labels.size(0))

            if i % config.logging.print_freq == 0:
                logger.info(
                    ('Test: [{0}/{1},mAP:{map:.3f}]\t'.format(i, len(val_loader), map=mAP.avg * 100)))

    logger.info(('Testing Results mAP === {mAP_result:.3f}'.format(mAP_result=mAP.avg * 100)))
    return mAP.avg * 100, sims_list, labels_list


def save_sims(output_list, labels_list):
    outputs_sim = torch.cat(output_list, dim=0)
    labels_list_res = torch.cat(labels_list, dim=0)
    prec = accuracy(outputs_sim, labels_list_res, topk=(1, 5))
    torch.save(outputs_sim, 'video_sentence_fusion/k400_video_sims.pt')
    torch.save(labels_list_res, 'video_sentence_fusion/k400_video_labels.pt')
    # print('outputs_sim.shape==', outputs_sim.shape)
    # print('labels_list_res.shape===', labels_list_res.shape)
    # print('top1====', prec[0].item())

if __name__ == '__main__':
    args = get_parser() 
    main(args)

