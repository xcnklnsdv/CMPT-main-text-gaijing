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


def consistency_loss(cls_list):
    #cls_list: list of [n_cls, 512]
    cls_stack = torch.stack(cls_list, dim=0)
    cls_mean = cls_stack.mean(dim=0, keepdim=True)
    return ((cls_stack - cls_mean) ** 2).mean()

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
    prompt_learner = MultiModalCompressPromptLearner(config,train_data_i.classes, model)
    def load_state_dict_flexible(model, state_dict):
        """灵活加载状态字典，跳过形状不匹配的参数"""
        model_dict = model.state_dict()
        # 过滤掉形状不匹配的参数
        filtered_dict = {}
        for k, v in state_dict.items():
            if k in model_dict:
                if model_dict[k].shape == v.shape:
                    filtered_dict[k] = v
                else:
                    print(f"跳过参数 {k}: 预训练形状 {v.shape} vs 当前模型形状 {model_dict[k].shape}")
            else:
                print(f"跳过参数 {k}: 当前模型中不存在")
        
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        return len(filtered_dict), len(state_dict)

    # 在你的代码中使用
    if config.pretrain:
        if os.path.isfile(config.pretrain):
            logger.info("=> loading checkpoint '{}'".format(config.pretrain))
            checkpoint = torch.load(config.pretrain, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            video_head.load_state_dict(checkpoint['fusion_model_state_dict'])
            
            # 加载新模块（如果存在）
            if 'patch_embed_mv_state_dict' in checkpoint:
                try:
                    loaded, total = load_state_dict_flexible(patch_embed_mv, checkpoint['patch_embed_mv_state_dict'])
                    logger.info(f"patch_embed_mv: 加载了 {loaded}/{total} 个参数")
                except NameError:
                    logger.warning("patch_embed_mv 未定义，跳过加载")
                    
            if 'patch_embed_res_state_dict' in checkpoint:
                try:
                    loaded, total = load_state_dict_flexible(patch_embed_res, checkpoint['patch_embed_res_state_dict'])
                    logger.info(f"patch_embed_res: 加载了 {loaded}/{total} 个参数")
                except NameError:
                    logger.warning("patch_embed_res 未定义，跳过加载")
                    
            if 'prompt_learner_state_dict' in checkpoint:
                try:
                    # 对 prompt_learner 也使用灵活加载
                    loaded, total = load_state_dict_flexible(prompt_learner, checkpoint['prompt_learner_state_dict'])
                    logger.info(f"prompt_learner: 加载了 {loaded}/{total} 个参数")
                except NameError:
                    logger.warning("prompt_learner 未定义，跳过加载")
                    
            del checkpoint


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
 
    # if args.distributed:
    #     model = DistributedDataParallel(model.cuda(), device_ids=[args.gpu])
    #     prompt_learner = DistributedDataParallel(prompt_learner.cuda(), device_ids=[args.gpu], find_unused_parameters=True)
    #     patch_embed_mv = DistributedDataParallel(patch_embed_mv.cuda(), device_ids=[args.gpu])
    #     patch_embed_res = DistributedDataParallel(patch_embed_res.cuda(), device_ids=[args.gpu])
    #     if config.network.sim_header == "None" and config.network.interaction in ['DP', 'VCS']:
    #         video_head_nomodule = video_head
    #     else:
    #         video_head = DistributedDataParallel(video_head.cuda(), device_ids=[args.gpu])
    #         video_head_nomodule = video_head.module

    if args.distributed:
        model = model.cuda()   # 不再包 DDP

        prompt_learner = DistributedDataParallel(
            prompt_learner.cuda(),
            device_ids=[args.gpu],
            find_unused_parameters=True
        )
        patch_embed_mv = DistributedDataParallel(
            patch_embed_mv.cuda(),
            device_ids=[args.gpu],
            find_unused_parameters=True
        )
        patch_embed_res = DistributedDataParallel(
            patch_embed_res.cuda(),
            device_ids=[args.gpu],
            find_unused_parameters=True
        )

        if config.network.sim_header == "None" and config.network.interaction in ['DP', 'VCS']:
            video_head_nomodule = video_head
        else:
            video_head = DistributedDataParallel(
                video_head.cuda(),
                device_ids=[args.gpu],
                find_unused_parameters=True
            )
            video_head_nomodule = video_head.module
    else:
        model = model.cuda()     


    # 在这里添加这三行代码
    patch_embed_mv_nomodule = patch_embed_mv.module if args.distributed else patch_embed_mv
    patch_embed_res_nomodule = patch_embed_res.module if args.distributed else patch_embed_res
    prompt_learner_nomodule = prompt_learner.module if args.distributed else prompt_learner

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

        train(model,  patch_embed_mv, patch_embed_res, video_head, train_loader_i,train_loader_r,train_loader_m,optimizer, criterion, scaler,
              epoch, device, lr_scheduler, config, prompt_learner, logger)

        if (epoch+1) % config.logging.eval_freq == 0:
            if config.data.dataset == 'charades':
                prec1, output_list, labels_list = validate_mAP(epoch, val_loader_i, prompt_learner, device, model, video_head, config, n_class, logger)
            else:
                prec1, output_list, labels_list = validate(epoch, patch_embed_mv, patch_embed_res,val_loader_i,val_loader_r,val_loader_m, prompt_learner, device, model, video_head, config, n_class, logger, save_score)

            # 所有 rank 先在这里对齐
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            
            if dist.get_rank() == 0:
                is_best = prec1 > best_prec1
                best_prec1 = max(prec1, best_prec1)
                logger.info('Testing: {}/{}'.format(prec1,best_prec1))
                logger.info('Saving:')
                filename = "{}/last_model.pt".format(working_dir)

                # epoch_saving(epoch, model.module, video_head_nomodule, optimizer, filename, patch_embed_mv_nomodule, patch_embed_res_nomodule, prompt_learner_nomodule)
                # if is_best:
                #     best_saving(working_dir, epoch, model.module, video_head_nomodule, optimizer, patch_embed_mv_nomodule, patch_embed_res_nomodule, prompt_learner_nomodule)
                #     if save_score:
                #         save_sims(output_list, labels_list)
            # 保存完之后，所有 rank 再对齐
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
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
        
        # prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision,cross = prompt_learner(mv_prompts, res_prompts)4
        # tokenized_prompts = prompt_learner.module.tokenized_prompts # n_cls 77
        # with autocast():
        #     if config.solver.loss_type in ['NCE', 'DS']:
        #         texts = tokenized_prompts[list_id]  # bs 77
        #         prompt = prompts[list_id]
        #         image_embedding, cls_embedding, text_embedding, logit_scale = model(images1,cross,texts, prompt,shared_ctx,deep_compound_prompts_vision,deep_compound_prompts_text,return_token=True)
        #         image_embedding = image_embedding.view(b,t,-1)
        #         # gather
        #         image_embedding = allgather(image_embedding)
        #         if text_embedding is not None:
        #             text_embedding = allgather(text_embedding)
        #         cls_embedding = allgather(cls_embedding)     

        #         logits = logit_scale * video_head(image_embedding, text_embedding, cls_embedding)
                
        #         list_id = gather_labels(list_id.to(device))  # bs -> n_gpu * bs

        #         ground_truth = torch.tensor(gen_label(list_id),dtype=image_embedding.dtype,device=device)
        #         # gt = [bs bs]
        #         loss_imgs = criterion(logits, ground_truth)
        #         loss_texts = criterion(logits.T, ground_truth)
        #         loss = (loss_imgs + loss_texts)/2
        #     else:
        #         raise NotImplementedError

        #     # loss regularization
        #     loss = loss / config.solver.grad_accumulation_steps

        out = prompt_learner(mv_prompts, res_prompts)

        expert_prompts = out["expert_prompts"]                  # list, len=6
        shared_ctx = out["shared_ctx"]
        deep_compound_prompts_text = out["text_deep_prompts"]
        deep_compound_prompts_vision = out["visual_deep_prompts"]
        cross = out["cross_prompts"]
        loss_orth = out["orth_loss"]

        tokenized_prompts = prompt_learner.module.tokenized_prompts  # [n_cls, 77]

        with autocast():
            lambda_orth = float(config.solver.lambda_orth)
            lambda_cons = float(config.solver.lambda_cons)
            if config.solver.loss_type in ['NCE', 'DS']:
                expert_logits = []
                expert_cls_embeddings = []

                # 1) 图像分支只算一次
                image_embedding = model.encode_image(
                    images1, cross, shared_ctx, deep_compound_prompts_vision
                )
                image_embedding = image_embedding.view(b, t, -1)
                image_embedding_g = allgather(image_embedding)

                # 2) logit scale 单独取
                logit_scale = model.logit_scale.exp()

                # 3) 文本分支算 6 次
                for prompts_i in expert_prompts:
                    texts_i = tokenized_prompts[list_id]     # [bs, 77]
                    prompt_i = prompts_i[list_id]    # [bs, 77, 512]

                    cls_embedding_i, text_embedding_i = model.encode_text(
                        prompt_i, texts_i, deep_compound_prompts_text, return_token=True
                    )

                    if text_embedding_i is not None:
                        text_embedding_i_g = allgather(text_embedding_i)
                    else:
                        text_embedding_i_g = None
                    cls_embedding_i_g = allgather(cls_embedding_i)

                    logits_i = logit_scale * video_head(
                        image_embedding_g, text_embedding_i_g, cls_embedding_i_g
                    )

                    expert_logits.append(logits_i)
                    expert_cls_embeddings.append(cls_embedding_i)

                logits = torch.stack(expert_logits, dim=0).mean(dim=0)
                loss_cons = consistency_loss(expert_cls_embeddings)

                list_id = gather_labels(list_id.to(device))
                ground_truth = torch.tensor(
                    gen_label(list_id),
                    dtype=logits.dtype,
                    device=device
                )

                loss_imgs = criterion(logits, ground_truth)
                loss_texts = criterion(logits.T, ground_truth)
                loss_cls = (loss_imgs + loss_texts) / 2

                loss = loss_cls + lambda_orth * loss_orth + lambda_cons * loss_cons
            else:
                raise NotImplementedError
        
    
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
             
            out = prompt_learner(mv_prompts, res_prompts)

            expert_prompts = out["expert_prompts"]
            shared_ctx = out["shared_ctx"]
            deep_compound_prompts_text = out["text_deep_prompts"]
            deep_compound_prompts_vision = out["visual_deep_prompts"]
            cross = out["cross_prompts"]

            image_features = model.encode_image(
                image_input1, cross, shared_ctx, deep_compound_prompts_vision
            ).view(b, t, -1)

            similarity_list = []
            for prompts_i in expert_prompts:
                cls_feature_i, text_features_i = model.encode_text(
                    prompts_i, text_inputs, deep_compound_prompts_text, return_token=True
                )
                sim_i = video_head(image_features, text_features_i, cls_feature_i)
                similarity_list.append(sim_i)

            similarity = torch.stack(similarity_list, dim=0).mean(dim=0)
            similarity = similarity.view(b, -1, n_class).softmax(dim=-1).mean(dim=1)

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

    # logger.info(('Testing Results mAP === {mAP_result:.3f}'.format(mAP_result=mAP.avg * 100)))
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


def analyze_trainable_parameters(model, video_head, patch_embed_mv, patch_embed_res, prompt_learner, logger):
    """
    分析所有模型组件的可训练参数
    """
    # logger.info("=" * 80)
    # logger.info("TRAINABLE PARAMETERS ANALYSIS")
    # logger.info("=" * 80)
    
    total_params = 0
    total_trainable_params = 0
    
    # 定义要分析的模型组件
    models_dict = {
        'CLIP Model': model,
        'Video Head': video_head,
        'Patch Embed MV': patch_embed_mv,
        'Patch Embed Residual': patch_embed_res,
        'Prompt Learner': prompt_learner
    }
    
    for model_name, model_component in models_dict.items():
        # logger.info(f"\n--- {model_name} ---")
        
        # 如果是DDP包装的模型，获取原始模块
        if hasattr(model_component, 'module'):
            actual_model = model_component.module
        else:
            actual_model = model_component
        
        model_total = 0
        model_trainable = 0
        trainable_layers = []
        frozen_layers = []
        
        # 分析每个参数
        for name, param in actual_model.named_parameters():
            param_count = param.numel()
            model_total += param_count
            
            if param.requires_grad:
                model_trainable += param_count
                trainable_layers.append((name, param_count, param.shape))
            else:
                frozen_layers.append((name, param_count, param.shape))
        
        # 打印模型统计信息
        # logger.info(f"Total parameters: {model_total:,}")
        # logger.info(f"Trainable parameters: {model_trainable:,}")
        # logger.info(f"Frozen parameters: {model_total - model_trainable:,}")
        # logger.info(f"Trainable ratio: {model_trainable/model_total*100:.2f}%")
        
        # 打印可训练层详情
        # if trainable_layers:
        #     logger.info(f"\nTrainable layers ({len(trainable_layers)}):")
        #     for name, count, shape in trainable_layers:
        #         logger.info(f"  {name}: {count:,} params, shape: {shape}")
        
        # 打印冻结层详情（只显示前10个，避免输出过长）
        # if frozen_layers:
        #     logger.info(f"\nFrozen layers ({len(frozen_layers)}):")
        #     for i, (name, count, shape) in enumerate(frozen_layers[:10]):
        #         logger.info(f"  {name}: {count:,} params, shape: {shape}")
        #     if len(frozen_layers) > 10:
        #         logger.info(f"  ... and {len(frozen_layers) - 10} more frozen layers")
        
        total_params += model_total
        total_trainable_params += model_trainable
    
    # # 总体统计
    # logger.info("=" * 80)
    # logger.info("OVERALL SUMMARY")
    # logger.info("=" * 80)
    # logger.info(f"Total parameters across all models: {total_params:,}")
    # logger.info(f"Total trainable parameters: {total_trainable_params:,}")
    # logger.info(f"Total frozen parameters: {total_params - total_trainable_params:,}")
    # logger.info(f"Overall trainable ratio: {total_trainable_params/total_params*100:.2f}%")
    
    # 内存估算
    trainable_memory_mb = total_trainable_params * 4 / (1024 * 1024)  # 假设float32
    total_memory_mb = total_params * 4 / (1024 * 1024)
    # logger.info(f"Estimated memory for trainable params: {trainable_memory_mb:.2f} MB")
    # logger.info(f"Estimated total model memory: {total_memory_mb:.2f} MB")
    
    # # 分析优化器参数组
    # logger.info("\n" + "=" * 80)
    # logger.info("OPTIMIZER PARAMETER GROUPS ANALYSIS")
    # logger.info("=" * 80)
    
    return {
        'total_params': total_params,
        'trainable_params': total_trainable_params,
        'frozen_params': total_params - total_trainable_params,
        'trainable_ratio': total_trainable_params/total_params*100,
        'memory_mb': trainable_memory_mb
    }

def analyze_optimizer_groups(optimizer, logger):
    """
    分析优化器参数组
    """
    logger.info("Optimizer parameter groups:")
    total_optimizer_params = 0
    
    for i, group in enumerate(optimizer.param_groups):
        group_params = sum(p.numel() for p in group['params'] if p.requires_grad)
        total_optimizer_params += group_params
        
    #     logger.info(f"Group {i}:")
    #     logger.info(f"  Learning rate: {group['lr']}")
    #     logger.info(f"  Parameters: {group_params:,}")
        
    #     # 尝试识别参数组对应的模块
    #     if len(group['params']) > 0:
    #         first_param = group['params'][0]
    #         logger.info(f"  First parameter shape: {first_param.shape}")
    
    # logger.info(f"Total parameters in optimizer: {total_optimizer_params:,}")
    return total_optimizer_params


if __name__ == '__main__':
    args = get_parser() 
    main(args)

