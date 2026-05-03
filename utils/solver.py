import torch.optim as optim
from utils.lr_scheduler import WarmupMultiStepLR, WarmupCosineAnnealingLR

def _optimizer(config, model, video_head, patch_embed_mv=None, patch_embed_res=None, prompt_learner=None):
    # 收集所有需要优化的参数
    param_groups = [
        {'params': model.parameters(), 'lr': config.solver.lr * config.solver.clip_ratio},
        {'params': video_head.parameters(), 'lr': config.solver.lr}
    ]
    
    # 添加新的模块参数
    if patch_embed_mv is not None:
        param_groups.append({'params': patch_embed_mv.parameters(), 'lr': config.solver.lr})
    if patch_embed_res is not None:
        param_groups.append({'params': patch_embed_res.parameters(), 'lr': config.solver.lr})
    if prompt_learner is not None:
        param_groups.append({'params': prompt_learner.parameters(), 'lr': config.solver.lr})
    
    if config.solver.optim == 'adam':
        optimizer = optim.Adam(param_groups,
                               lr=config.solver.lr * config.solver.clip_ratio, 
                               betas=(0.9, 0.999), eps=1e-8,
                               weight_decay=0.2)
        print('Adam')
    elif config.solver.optim == 'sgd':
        optimizer = optim.SGD(param_groups,
                              config.solver.lr * config.solver.clip_ratio,
                              momentum=config.solver.momentum,
                              weight_decay=config.solver.weight_decay)
        print('SGD')
    elif config.solver.optim == 'adamw':
        optimizer = optim.AdamW(param_groups,
                                betas=(0.9, 0.999), lr=config.solver.lr, eps=1e-8,
                                weight_decay=config.solver.weight_decay)
    else:
        raise ValueError('Unknown optimizer: {}'.format(config.solver.optim))
    return optimizer


def _lr_scheduler(config, optimizer):
    if config.solver.type == 'cosine':
        lr_scheduler = WarmupCosineAnnealingLR(
            optimizer,
            config.solver.epochs,
            warmup_epochs=config.solver.lr_warmup_step
        )
    elif config.solver.type == 'multistep':
        if isinstance(config.solver.lr_decay_step, list):
            milestones = config.solver.lr_decay_step
        elif isinstance(config.solver.lr_decay_step, int):
            milestones = [
                config.solver.lr_decay_step * (i + 1)
                for i in range(config.solver.epochs //
                               config.solver.lr_decay_step)]
        else:
            raise ValueError("error learning rate decay step: {}".format(type(config.solver.lr_decay_step)))
        lr_scheduler = WarmupMultiStepLR(
            optimizer,
            milestones,
            warmup_epochs=config.solver.lr_warmup_step
        )
    else:
        raise ValueError('Unknown lr scheduler: {}'.format(config.solver.type))
    return lr_scheduler


