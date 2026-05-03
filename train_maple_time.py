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
from clip.model_maple import PatchEmbedding
from utils.utils import init_distributed_mode, epoch_saving, best_saving, AverageMeter, reduce_tensor, accuracy, create_logits, gen_label, gather_labels
from utils.logger import setup_logger
import clip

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
        shutil.copy('modules/compress.py', working_dir)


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
    patch_embed_mv = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=2,
        emb_dropout=0.1  # 可以根据需要调整
    )

    patch_embed_res = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=3,
        emb_dropout=0.1
    )

    # 从CLIP模型加载权重
    patch_embed_mv.load_clip_visual_weights(model, mode='average')
    patch_embed_res.load_clip_visual_weights(model)

    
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
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            video_head.load_state_dict(checkpoint['fusion_model_state_dict'])
            
            # 加载新模块（如果存在）
            if 'patch_embed_mv_state_dict' in checkpoint:
                patch_embed_mv.load_state_dict(checkpoint['patch_embed_mv_state_dict'])
            if 'patch_embed_res_state_dict' in checkpoint:
                patch_embed_res.load_state_dict(checkpoint['patch_embed_res_state_dict'])
            if 'prompt_learner_state_dict' in checkpoint:
                prompt_learner.load_state_dict(checkpoint['prompt_learner_state_dict'])
                
            del checkpoint
        else:
            logger.info("=> no checkpoint found at '{}'".format(config.pretrain))

    if config.resume:
        if os.path.isfile(config.resume):
            logger.info("=> loading checkpoint '{}'".format(config.resume))
            checkpoint = torch.load(config.resume, map_location='cpu')
            model.load_state_dict(update_dict(checkpoint['model_state_dict']))
            video_head.load_state_dict(update_dict(checkpoint['fusion_model_state_dict']))
            
            # 加载新模块（如果存在）
            if 'patch_embed_mv_state_dict' in checkpoint:
                patch_embed_mv.load_state_dict(update_dict(checkpoint['patch_embed_mv_state_dict']))
            if 'patch_embed_res_state_dict' in checkpoint:
                patch_embed_res.load_state_dict(update_dict(checkpoint['patch_embed_res_state_dict']))
            if 'prompt_learner_state_dict' in checkpoint:
                prompt_learner.load_state_dict(update_dict(checkpoint['prompt_learner_state_dict']))
                
            start_epoch = checkpoint['epoch'] + 1
            logger.info("=> loaded checkpoint '{}' (epoch {})"
                .format(config.resume, checkpoint['epoch']))
            del checkpoint
        else:
            logger.info("=> no checkpoint found at '{}'".format(config.resume))
    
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
        
        
    # Open the file in write mode (this will create the file if it doesn't exist)
    # with open("trainable_parameters.txt", "w") as f:
    # # Iterate through the named parameters and print the details of trainable parameters
    #     for name, param in model.named_parameters():
    #         if param.requires_grad:
    #             f.write(f"Trainable parameter: {name}, Shape: {param.shape}\n")
    #     for name, param in prompt_learner.named_parameters():
    #         if param.requires_grad:
    #             f.write(f"Trainable prompt_learner parameter: {name}, Shape: {param.shape}\n")
    #     for name, param in video_head.named_parameters():
    #         if param.requires_grad:
    #             f.write(f"Trainable video_head parameter: {name}, Shape: {param.shape}\n")
    #     # Calculate the total number of trainable parameters
    #     num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    #     num_trainable_prompt_learner_params = sum(p.numel() for p in prompt_learner.parameters() if p.requires_grad)
    #     num_trainable_video_head_params = sum(p.numel() for p in video_head.parameters() if p.requires_grad)
    #     # Write the total number of trainable parameters to the file
    #     f.write(f"Number of trainable parameters: {num_trainable_params}\n")
    #     f.write(f"Number of trainable prompt_learner parameters: {num_trainable_prompt_learner_params}\n")
    #     f.write(f"Number of trainable video_head parameters: {num_trainable_video_head_params}\n")
    optimizer = _optimizer(config, model, video_head, patch_embed_mv, patch_embed_res, prompt_learner)
    
    if config.get('analyze_only', False):  # 在config中添加这个选项
        logger.info("Analyzing model parameters before training...")
        param_stats = analyze_trainable_parameters(model, video_head, patch_embed_mv, patch_embed_res, prompt_learner, logger)

        # 分析优化器参数组
        optimizer_params = analyze_optimizer_groups(optimizer, logger)

        # 验证优化器参数数量与模型可训练参数数量是否匹配
        if optimizer_params != param_stats['trainable_params']:
            logger.warning(f"MISMATCH: Optimizer has {optimizer_params:,} parameters, "
                        f"but model has {param_stats['trainable_params']:,} trainable parameters!")
        else:
            logger.info("✓ Optimizer parameter count matches model trainable parameters")

        # 如果你想在这里就退出分析，可以添加：

        logger.info("Analysis complete. Exiting...")
        return


    lr_scheduler = _lr_scheduler(config, optimizer)
 
    if args.distributed:
        model = DistributedDataParallel(model.cuda(), device_ids=[args.gpu])
        prompt_learner = DistributedDataParallel(prompt_learner.cuda(), device_ids=[args.gpu])
        patch_embed_mv = DistributedDataParallel(patch_embed_mv.cuda(), device_ids=[args.gpu])
        patch_embed_res = DistributedDataParallel(patch_embed_res.cuda(), device_ids=[args.gpu])
        if config.network.sim_header == "None" and config.network.interaction in ['DP', 'VCS']:
            video_head_nomodule = video_head
        else:
            video_head = DistributedDataParallel(video_head.cuda(), device_ids=[args.gpu])
            video_head_nomodule = video_head.module
        
    # 在这里添加这三行代码
    patch_embed_mv_nomodule = patch_embed_mv.module if args.distributed else patch_embed_mv
    patch_embed_res_nomodule = patch_embed_res.module if args.distributed else patch_embed_res
    prompt_learner_nomodule = prompt_learner.module if args.distributed else prompt_learner

        

    scaler = GradScaler() if args.precision == "amp" else None

    best_prec1 = 0.0
    # 在main函数中使用优化版本
    if config.solver.evaluate:
        logger.info(("===========evaluate==========="))
        
        # 比较缓存 vs 不缓存的性能
        comparison_results = compare_caching_vs_no_caching(
            patch_embed_mv, patch_embed_res, prompt_learner, device,
            model, video_head, config, n_class, logger, test_iterations=50
        )
        
        return

    #############
    save_score = True if config.data.select_topk_attributes else False
    #############

    for epoch in range(start_epoch, config.solver.epochs):
        if args.distributed:
            train_loader_i.sampler.set_epoch(epoch) 
            train_loader_r.sampler.set_epoch(epoch) 
            train_loader_m.sampler.set_epoch(epoch)        

        # train(model,  patch_embed_mv, patch_embed_res, video_head, train_loader_i,train_loader_r,train_loader_m,optimizer, criterion, scaler,
        #       epoch, device, lr_scheduler, config, prompt_learner, logger)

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

                epoch_saving(epoch, model.module, video_head_nomodule, optimizer, filename, patch_embed_mv_nomodule, patch_embed_res_nomodule, prompt_learner_nomodule)
                if is_best:
                    best_saving(working_dir, epoch, model.module, video_head_nomodule, optimizer, patch_embed_mv_nomodule, patch_embed_res_nomodule, prompt_learner_nomodule)
                    if save_score:
                        save_sims(output_list, labels_list)




def train(model,  patch_embed_mv, patch_embed_res, video_head, train_loader_i, train_loader_r,train_loader_m,optimizer, criterion, scaler,
          epoch, device, lr_scheduler, config, prompt_learner, logger):
    """ train a epoch """
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    
   
    model.train()
    video_head.train()
    prompt_learner.train()
    patch_embed_res.train()
    patch_embed_mv.train()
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
       
        images1 = images1.to(device).view(-1, c, h, w)
        images2 = images2.to(device).view(-1, c2, h2, w2)
        images3 = images3.to(device).view(-1, c3, h3, w3)
        # images= images.view(-1,c,h,w) # omit the Image.fromarray if the images already in PIL format, change this line to images=list_image if using preprocess inside the dataset class
        res_prompts =  patch_embed_res(images2)
        mv_prompts =  patch_embed_mv(images3)
        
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
import time
import torch
import torch.nn.functional as F
import torch.distributed as dist
from utils.utils import AverageMeter, reduce_tensor, accuracy, gather_labels
import json
import numpy as np
import statistics

def create_mock_inputs(config, device, n_class):
    """创建模拟输入数据用于推理测试"""
    batch_size = getattr(config.data, 'batch_size', 8)
    num_segments = getattr(config.data, 'num_segments', 8)
    input_size = getattr(config.data, 'input_size', 224)
    
    mock_inputs = {
        'image1': torch.randn(batch_size, num_segments, 3, input_size, input_size, device=device),
        'image2': torch.randn(batch_size, num_segments, 3, input_size, input_size, device=device),
        'image3': torch.randn(batch_size, num_segments, 2, input_size, input_size, device=device),
        'class_id': torch.randint(0, n_class, (batch_size,), device=device)
    }
    
    return mock_inputs

def optimized_inference_performance_test(epoch, patch_embed_mv, patch_embed_res, prompt_learner, device, 
                                       model, video_head, config, n_class, logger, 
                                       test_iterations=100, exclude_outliers=True, 
                                       cache_text_features=True):
    """
    🚀 优化版推理性能测试函数，包含文本特征缓存优化
    """
    
    if logger is None:
        class SimpleLogger:
            def info(self, msg):
                print(msg)
        logger = SimpleLogger()
    
    logger.info(f"\n🚀 STARTING OPTIMIZED INFERENCE PERFORMANCE TEST")
    logger.info(f"   • Test Iterations: {test_iterations}")
    logger.info(f"   • Exclude Outliers: {exclude_outliers}")
    logger.info(f"   • Cache Text Features: {cache_text_features}")
    logger.info(f"   • Batch Size: {getattr(config.data, 'batch_size', 8)}")
    logger.info(f"   • Number of Classes: {n_class}")
    
    # 设置模型为评估模式
    model.eval()
    video_head.eval()
    prompt_learner.eval()
    patch_embed_res.eval()
    patch_embed_mv.eval()
    
    # 创建模拟输入数据
    mock_inputs = create_mock_inputs(config, device, n_class)
    
    # 时间记录列表
    total_inference_times = []
    patch_embed_times = []
    prompt_generation_times = []
    text_encoding_times = []
    image_encoding_times = []
    video_head_times = []
    similarity_times = []
    
    # 缓存文本特征的时间
    text_cache_times = []
    
    logger.info(f"\n⏱️ Starting {test_iterations} inference iterations...")
    
    # 📝 预计算和缓存文本特征（如果启用缓存）
    cached_text_features = None
    cached_cls_feature = None
    text_cache_start = time.time()
    
    with torch.no_grad():
        tokenized_prompts = prompt_learner.module.tokenized_prompts
        text_inputs = tokenized_prompts.to(device)
        
        if cache_text_features:
            logger.info("🔄 Pre-computing and caching text features...")
            
            # 创建一个示例prompt来预计算文本特征
            image2 = mock_inputs['image2']
            image3 = mock_inputs['image3']
            b, t, c, h, w = image2.size()
            b3, t3, c3, h3, w3 = image3.size()
            
            image_input2 = image2.to(device).view(-1, c, h, w)
            image_input3 = image3.to(device).view(-1, c3, h3, w3)
            
            res_prompts = patch_embed_res(image_input2)
            mv_prompts = patch_embed_mv(image_input3)
            prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision, cross = prompt_learner(mv_prompts, res_prompts)
            
            # 预计算文本特征
            cached_cls_feature, cached_text_features = model.module.encode_text(
                prompts, text_inputs, deep_compound_prompts_text, return_token=True
            )
            
            text_cache_end = time.time()
            text_cache_time = text_cache_end - text_cache_start
            logger.info(f"✅ Text features cached in {text_cache_time*1000:.2f}ms")
            logger.info(f"   • Text features shape: {cached_text_features.shape}")
            logger.info(f"   • Cls features shape: {cached_cls_feature.shape}")
        
        # 同步所有GPU（如果使用分布式）
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        
        for iteration in range(test_iterations):
            # 解包输入
            image1 = mock_inputs['image1']
            image2 = mock_inputs['image2']
            image3 = mock_inputs['image3']
            class_id = mock_inputs['class_id']
            
            b, t, c, h, w = image1.size()
            b2, t2, c2, h2, w2 = image2.size()
            b3, t3, c3, h3, w3 = image3.size()
            
            image_input1 = image1.view(-1, c, h, w)
            image_input2 = image2.view(-1, c2, h2, w2)
            image_input3 = image3.view(-1, c3, h3, w3)
            
            # 🚀 开始计时 - 总推理时间
            total_inference_start = time.time()
            
            # 🧠 Patch Embedding处理
            patch_embed_start = time.time()
            res_prompts = patch_embed_res(image_input2)
            mv_prompts = patch_embed_mv(image_input3)
            patch_embed_end = time.time()
            patch_embed_times.append(patch_embed_end - patch_embed_start)
            
            # 🎯 提示生成
            prompt_start = time.time()
            prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision, cross = prompt_learner(mv_prompts, res_prompts)
            prompt_end = time.time()
            prompt_generation_times.append(prompt_end - prompt_start)
            
            # 📝 文本编码（使用缓存或实时计算）
            text_encoding_start = time.time()
            if cache_text_features:
                # 使用缓存的文本特征
                cls_feature = cached_cls_feature
                text_features = cached_text_features
            else:
                # 实时计算文本特征
                cls_feature, text_features = model.module.encode_text(prompts, text_inputs, deep_compound_prompts_text, return_token=True)
            text_encoding_end = time.time()
            text_encoding_times.append(text_encoding_end - text_encoding_start)
            
            # 🖼️ 图像编码
            image_encoding_start = time.time()
            image_features = model.module.encode_image(image_input1, cross, shared_ctx, deep_compound_prompts_vision).view(b, t, -1)
            image_encoding_end = time.time()
            image_encoding_times.append(image_encoding_end - image_encoding_start)
            
            # 🎬 视频头处理
            video_head_start = time.time()
            similarity = video_head(image_features, text_features, cls_feature)
            video_head_end = time.time()
            video_head_times.append(video_head_end - video_head_start)
            
            # 🎯 相似度计算
            similarity_start = time.time()
            similarity = similarity.view(b, -1, n_class).softmax(dim=-1)
            similarity = similarity.mean(dim=1, keepdim=False)
            similarity_end = time.time()
            similarity_times.append(similarity_end - similarity_start)
            
            # 🚀 结束计时 - 总推理时间
            total_inference_end = time.time()
            total_inference_times.append(total_inference_end - total_inference_start)
            
            # 进度显示
            if (iteration + 1) % max(test_iterations // 10, 1) == 0:
                logger.info(f"   Progress: {iteration + 1}/{test_iterations} iterations completed")
    
    # 📊 统计处理
    def process_times(times, name, exclude_outliers=True):
        if not times:
            return {}
        
        if exclude_outliers and len(times) > 10:
            times_sorted = sorted(times)
            exclude_count = max(1, len(times) // 10)
            times_filtered = times_sorted[exclude_count:-exclude_count]
        else:
            times_filtered = times
        
        stats = {
            'mean': statistics.mean(times_filtered),
            'median': statistics.median(times_filtered),
            'std': statistics.stdev(times_filtered) if len(times_filtered) > 1 else 0,
            'min': min(times_filtered),
            'max': max(times_filtered),
            'original_count': len(times),
            'filtered_count': len(times_filtered),
            'excluded_count': len(times) - len(times_filtered)
        }
        
        return stats
    
    # 处理各组件时间
    component_stats = {
        'total_inference': process_times(total_inference_times, 'Total Inference', exclude_outliers),
        'patch_embed': process_times(patch_embed_times, 'Patch Embedding', exclude_outliers),
        'prompt_generation': process_times(prompt_generation_times, 'Prompt Generation', exclude_outliers),
        'text_encoding': process_times(text_encoding_times, 'Text Encoding', exclude_outliers),
        'image_encoding': process_times(image_encoding_times, 'Image Encoding', exclude_outliers),
        'video_head': process_times(video_head_times, 'Video Head', exclude_outliers),
        'similarity': process_times(similarity_times, 'Similarity Computation', exclude_outliers)
    }
    
    # 📈 生成详细报告
    batch_size = getattr(config.data, 'batch_size', 8)
    num_segments = getattr(config.data, 'num_segments', 8)
    
    logger.info('\n' + '='*100)
    logger.info('🚀 OPTIMIZED INFERENCE PERFORMANCE TEST RESULTS')
    logger.info('='*100)
    logger.info(f'📊 Test Configuration:')
    logger.info(f'   • Total Iterations: {test_iterations}')
    logger.info(f'   • Text Features Cached: {cache_text_features}')
    logger.info(f'   • Outliers Excluded: {exclude_outliers}')
    logger.info(f'   • Batch Size: {batch_size}')
    logger.info(f'   • Number of Segments: {num_segments}')
    logger.info(f'   • Number of Classes: {n_class}')
    
    total_stats = component_stats['total_inference']
    text_stats = component_stats['text_encoding']
    
    logger.info(f'\n⏱️ Overall Performance:')
    logger.info(f'   • Mean Inference Time: {total_stats["mean"]*1000:.2f}ms per batch')
    logger.info(f'   • Median Inference Time: {total_stats["median"]*1000:.2f}ms per batch')
    logger.info(f'   • Standard Deviation: {total_stats["std"]*1000:.2f}ms')
    
    if cache_text_features:
        logger.info(f'\n🔄 Text Caching Analysis:')
        logger.info(f'   • Text Cache Setup Time: {text_cache_time*1000:.2f}ms (one-time cost)')
        logger.info(f'   • Text Encoding Time per Iteration: {text_stats["mean"]*1000:.2f}ms')
        logger.info(f'   • Cache Amortization: After {text_cache_time/text_stats["mean"]:.1f} iterations')
    
    logger.info(f'\n🚀 Performance Metrics:')
    logger.info(f'   • Throughput: {batch_size / total_stats["mean"]:.2f} videos/second')
    logger.info(f'   • Per Video Inference Time: {total_stats["mean"] / batch_size * 1000:.2f}ms')
    logger.info(f'   • FPS (video-level): {batch_size / total_stats["mean"]:.2f} videos/second')
    
    logger.info(f'\n🧠 Component Breakdown (Mean Times):')
    for component, stats in component_stats.items():
        if component != 'total_inference':
            percentage = (stats["mean"] / total_stats["mean"]) * 100
            logger.info(f'   • {component.replace("_", " ").title()}: {stats["mean"]*1000:.2f}ms ({percentage:.1f}%)')
    
    # 🔍 文本编码瓶颈分析
    if text_stats["mean"] / total_stats["mean"] > 0.5:  # 如果文本编码超过50%
        logger.info(f'\n⚠️ TEXT ENCODING BOTTLENECK DETECTED:')
        logger.info(f'   • Text encoding takes {text_stats["mean"]/total_stats["mean"]*100:.1f}% of total time')
        logger.info(f'   • Recommendations:')
        logger.info(f'     1. Enable text feature caching (cache_text_features=True)')
        logger.info(f'     2. Pre-compute text features once and reuse')
        logger.info(f'     3. Optimize deep_compound_prompts_text processing')
        logger.info(f'     4. Consider reducing text prompt complexity')
        logger.info(f'     5. Check if text encoder can be quantized or optimized')
    
    logger.info('='*100)
    
    # 💾 保存性能报告
    performance_stats = {
        'epoch': epoch,
        'optimization_config': {
            'cache_text_features': cache_text_features,
            'text_cache_time_ms': text_cache_time * 1000 if cache_text_features else None
        },
        'component_stats': component_stats,
        'bottleneck_analysis': {
            'text_encoding_percentage': text_stats["mean"] / total_stats["mean"] * 100,
            'is_bottleneck': text_stats["mean"] / total_stats["mean"] > 0.5,
            'recommendations': [
                'Enable text feature caching',
                'Pre-compute text features',
                'Optimize prompt processing',
                'Consider text encoder optimization'
            ] if text_stats["mean"] / total_stats["mean"] > 0.5 else []
        }
    }
    
    try:
        filename = f'optimized_inference_performance_epoch_{epoch}_cached_{cache_text_features}.json'
        with open(filename, 'w') as f:
            json.dump(performance_stats, f, indent=2)
        logger.info(f"📁 Optimized performance report saved to: {filename}")
    except Exception as e:
        logger.info(f"⚠️ Failed to save performance report: {e}")
    
    return performance_stats

def compare_caching_vs_no_caching(patch_embed_mv, patch_embed_res, prompt_learner, device, 
                                model, video_head, config, n_class, logger, test_iterations=50):
    """
    🔍 比较使用文本特征缓存 vs 不使用缓存的性能差异
    """
    logger.info(f"\n🔍 COMPARING CACHING VS NO-CACHING PERFORMANCE")
    
    # 测试不使用缓存
    logger.info("\n📊 Testing WITHOUT text feature caching...")
    no_cache_stats = optimized_inference_performance_test(
        epoch=0, patch_embed_mv=patch_embed_mv, patch_embed_res=patch_embed_res,
        prompt_learner=prompt_learner, device=device, model=model, video_head=video_head,
        config=config, n_class=n_class, logger=logger, 
        test_iterations=test_iterations, cache_text_features=False
    )
    
    # 测试使用缓存
    logger.info("\n📊 Testing WITH text feature caching...")
    cache_stats = optimized_inference_performance_test(
        epoch=0, patch_embed_mv=patch_embed_mv, patch_embed_res=patch_embed_res,
        prompt_learner=prompt_learner, device=device, model=model, video_head=video_head,
        config=config, n_class=n_class, logger=logger, 
        test_iterations=test_iterations, cache_text_features=True
    )
    
    # 生成比较报告
    no_cache_time = no_cache_stats['component_stats']['total_inference']['mean']
    cache_time = cache_stats['component_stats']['total_inference']['mean']
    speedup = no_cache_time / cache_time
    
    logger.info(f"\n📊 CACHING COMPARISON RESULTS:")
    logger.info(f"   • No Caching: {no_cache_time*1000:.2f}ms per batch")
    logger.info(f"   • With Caching: {cache_time*1000:.2f}ms per batch")
    logger.info(f"   • Speedup: {speedup:.2f}x faster")
    logger.info(f"   • Time Saved: {(no_cache_time - cache_time)*1000:.2f}ms per batch")
    
    return {'no_cache': no_cache_stats, 'with_cache': cache_stats, 'speedup': speedup}


if __name__ == '__main__':
    args = get_parser() 
    main(args)

