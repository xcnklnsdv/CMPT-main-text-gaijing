import torch
import os

def analyze_checkpoint(checkpoint_path):
    """
    详细分析checkpoint文件中的所有参数形状
    """
    print(f"正在分析checkpoint: {checkpoint_path}")
    print("=" * 80)
    
    # 检查文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"错误: 文件 {checkpoint_path} 不存在!")
        return
    
    try:
        # 加载checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"成功加载checkpoint!")
        print(f"文件大小: {os.path.getsize(checkpoint_path) / (1024*1024):.2f} MB")
        print()
        
        # 显示checkpoint的主要键
        print("Checkpoint主要键:")
        for key in checkpoint.keys():
            if isinstance(checkpoint[key], dict):
                print(f"  {key}: dict with {len(checkpoint[key])} items")
            elif isinstance(checkpoint[key], torch.Tensor):
                print(f"  {key}: tensor {checkpoint[key].shape}")
            else:
                print(f"  {key}: {type(checkpoint[key])}")
        print()
        
        # 详细分析每个state_dict
        for main_key in checkpoint.keys():
            if 'state_dict' in main_key and isinstance(checkpoint[main_key], dict):
                print(f"\n{'='*60}")
                print(f"分析 {main_key}:")
                print(f"{'='*60}")
                
                state_dict = checkpoint[main_key]
                print(f"总参数数量: {len(state_dict)}")
                
                # 按参数名排序
                sorted_params = sorted(state_dict.items())
                
                for param_name, param_tensor in sorted_params:
                    if isinstance(param_tensor, torch.Tensor):
                        shape_str = str(list(param_tensor.shape))
                        num_elements = param_tensor.numel()
                        dtype = param_tensor.dtype
                        print(f"  {param_name:<40} | Shape: {shape_str:<20} | Elements: {num_elements:<10} | Type: {dtype}")
                    else:
                        print(f"  {param_name:<40} | Type: {type(param_tensor)}")
                
                # 统计信息
                total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
                print(f"\n总参数量: {total_params:,}")
                print(f"总参数大小: {total_params * 4 / (1024*1024):.2f} MB (假设float32)")
        
        # 如果有其他重要信息
        if 'epoch' in checkpoint:
            print(f"\nEpoch: {checkpoint['epoch']}")
        if 'best_acc1' in checkpoint:
            print(f"Best Accuracy: {checkpoint['best_acc1']}")
        if 'optimizer' in checkpoint:
            print(f"Optimizer state available: Yes")
        if 'scheduler' in checkpoint:
            print(f"Scheduler state available: Yes")
            
    except Exception as e:
        print(f"加载checkpoint时出错: {e}")
        print(f"错误类型: {type(e).__name__}")

# 主函数
if __name__ == "__main__":
    checkpoint_path = "/home/fuh/BIKE-main/exps/k400/ViT-B/16/30epoch_76.37/model_best.pt"
    
    # 分析checkpoint
    analyze_checkpoint(checkpoint_path)
