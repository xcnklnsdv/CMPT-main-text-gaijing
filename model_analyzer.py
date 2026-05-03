import os
import sys
import argparse
import torch
import yaml
from dotmap import DotMap
import clip
from thop import profile, clever_format

# 导入必要的模块
sys.path.append('.')  # 确保可以导入当前目录下的模块
from modules.video_clip import video_header

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', type=str, default='clip.yaml', help='global config file')
    args = parser.parse_args()
    return args

def main(args):
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config = DotMap(config)
    
    print("正在加载模型...")
    
    # 获取设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 检查配置中是否存在residual_layers_to_use参数
    residual_layers = config.network.get('residual_layers_to_use', None)
    
    # 加载CLIP模型
    model, clip_state_dict = clip.load(
        config.network.arch,
        device=device, jit=False,
        internal_modeling=config.network.tm,
        Block=config.network.Block,
        T=config.data.num_segments,
        dropout=config.network.drop_out,
        emb_dropout=config.network.emb_dropout,
        pretrain=config.network.init,
        joint_st=config.network.joint_st,
        residual_layers_to_use=residual_layers)
    
    video_head = video_header(
        config.network.sim_header,
        config.network.interaction,
        clip_state_dict)
    
    # 计算总参数量
    total_params_model = sum(p.numel() for p in model.parameters())
    total_params_head = sum(p.numel() for p in video_head.parameters())
    total_params = total_params_model + total_params_head
    
    # 计算可训练参数量
    trainable_params_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_params_head = sum(p.numel() for p in video_head.parameters() if p.requires_grad)
    trainable_params = trainable_params_model + trainable_params_head
    
    print(f"\n模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"固定参数量: {total_params - trainable_params:,}")
    print(f"CLIP模型参数量: {total_params_model:,}")
    print(f"视频头部参数量: {total_params_head:,}")
    
    # 计算GFLOPs
    try:
        # 准备输入数据
        batch_size = 1
        num_frames = config.data.num_segments
        c = 3  # 通道数
        h, w = 224, 224  # 高宽
        
        # 重塑输入以匹配模型输入要求
        dummy_input = torch.randn(batch_size * num_frames, c, h, w).to(device)
        dummy_residual = torch.randn(batch_size * num_frames, c, h, w).to(device)
        dummy_text = torch.randint(0, 49407, (batch_size, 77)).to(device)
        
        # 计算FLOPs
        model.eval()  # 设置为评估模式
        macs, params = profile(model, inputs=(dummy_input, dummy_residual, dummy_text, False))
        macs, params = clever_format([macs, params], "%.3f")
        
        print(f"GFLOPs: {macs}")
        
        # 如果需要单独计算视频头部的GFLOPs
        b, t = batch_size, num_frames
        feature_dim = model.visual.output_dim  # 获取特征维度
        dummy_image_features = torch.randn(b, t, feature_dim).to(device)
        dummy_text_features = torch.randn(1, 77, feature_dim).to(device)
        dummy_cls_features = torch.randn(1, feature_dim).to(device)
        
        video_head.eval()
        macs_head, params_head = profile(video_head, inputs=(dummy_image_features, dummy_text_features, dummy_cls_features))
        macs_head, params_head = clever_format([macs_head, params_head], "%.3f")
        
        print(f"视频头部GFLOPs: {macs_head}")
        
    except Exception as e:
        print(f"计算GFLOPs时出错: {e}")
        print("提示: 确保已安装thop库 - pip install thop")

if __name__ == "__main__":
    args = get_parser()
    main(args)