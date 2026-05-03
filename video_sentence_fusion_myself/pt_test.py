import torch
import os
import pickle
import numpy as np
from collections import Counter

def analyze_pt_file(file_path):
    """
    分析 .pt 文件的内容
    """
    if not os.path.exists(file_path):
        print(f"错误: 文件 {file_path} 不存在")
        return
    
    # 获取文件基本信息
    file_size = os.path.getsize(file_path)
    print(f"文件: {file_path}")
    print(f"文件大小: {file_size:,} 字节 ({file_size/1024/1024:.2f} MB)")
    print("-" * 50)
    
    try:
        # 方法1: 使用 torch.load 读取
        print("尝试使用 torch.load 读取...")
        data = torch.load(file_path, map_location='cpu')
        
        print(f"✓ 成功读取文件")
        print(f"数据类型: {type(data)}")
        
        # 分析不同类型的数据
        if isinstance(data, dict):
            print(f"字典包含 {len(data)} 个键:")
            for key, value in data.items():
                print(f"  '{key}': {type(value)}")
                if torch.is_tensor(value):
                    print(f"    形状: {value.shape}, 数据类型: {value.dtype}")
                    print(f"    设备: {value.device}")
                    if value.numel() < 20:  # 如果元素少，显示全部
                        print(f"    值: {value}")
                    else:  # 否则显示统计信息
                        print(f"    范围: [{value.min():.4f}, {value.max():.4f}]")
                        # 只对浮点数类型计算均值和标准差
                        if value.dtype.is_floating_point:
                            print(f"    均值: {value.mean():.4f}, 标准差: {value.std():.4f}")
                        else:
                            # 对整数类型显示分布信息
                            unique_vals, counts = torch.unique(value, return_counts=True)
                            print(f"    唯一值数量: {len(unique_vals)}")
                            if len(unique_vals) <= 10:
                                print(f"    值分布: {dict(zip(unique_vals.tolist(), counts.tolist()))}")
                            else:
                                print(f"    前10个最常见的值:")
                                sorted_indices = torch.argsort(counts, descending=True)
                                for i in range(min(10, len(unique_vals))):
                                    idx = sorted_indices[i]
                                    print(f"      {unique_vals[idx].item()}: {counts[idx].item()}次")
                elif isinstance(value, (list, tuple)):
                    print(f"    长度: {len(value)}")
                    if len(value) > 0:
                        print(f"    第一个元素类型: {type(value[0])}")
                elif isinstance(value, (int, float, str)):
                    print(f"    值: {value}")
                print()
                
        elif torch.is_tensor(data):
            print("这是一个张量:")
            print(f"  形状: {data.shape}")
            print(f"  数据类型: {data.dtype}")
            print(f"  设备: {data.device}")
            print(f"  元素总数: {data.numel():,}")
            
            if data.numel() < 50:
                print(f"  完整内容:\\n{data}")
            else:
                print(f"  数值范围: [{data.min():.4f}, {data.max():.4f}]")
                
                # 只对浮点数类型计算均值和标准差
                if data.dtype.is_floating_point:
                    print(f"  均值: {data.mean():.4f}")
                    print(f"  标准差: {data.std():.4f}")
                else:
                    # 对整数类型显示分布信息
                    unique_vals, counts = torch.unique(data, return_counts=True)
                    print(f"  唯一值数量: {len(unique_vals)}")
                    
                    if len(unique_vals) <= 20:
                        print(f"  完整值分布:")
                        value_counts = dict(zip(unique_vals.tolist(), counts.tolist()))
                        for val in sorted(value_counts.keys()):
                            print(f"    {val}: {value_counts[val]}次")
                    else:
                        print(f"  前10个最常见的值:")
                        sorted_indices = torch.argsort(counts, descending=True)
                        for i in range(min(10, len(unique_vals))):
                            idx = sorted_indices[i]
                            print(f"    {unique_vals[idx].item()}: {counts[idx].item()}次")
                
                print(f"  前20个元素: {data.flatten()[:20].tolist()}")
                
        elif isinstance(data, (list, tuple)):
            print(f"这是一个{type(data).__name__}，包含 {len(data)} 个元素")
            for i, item in enumerate(data[:5]):  # 只显示前5个
                print(f"  [{i}]: {type(item)}")
                if torch.is_tensor(item):
                    print(f"       形状: {item.shape}, 类型: {item.dtype}")
            if len(data) > 5:
                print(f"  ... 还有 {len(data)-5} 个元素")
                
        else:
            print(f"未知数据类型，内容预览: {str(data)[:200]}...")
            
    except Exception as e:
        print(f"✗ torch.load 失败: {e}")
        
        # 方法2: 尝试用pickle读取
        try:
            print("\\n尝试使用 pickle 读取...")
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            print(f"✓ pickle 读取成功")
            print(f"数据类型: {type(data)}")
            print(f"内容预览: {str(data)[:200]}...")
        except Exception as e2:
            print(f"✗ pickle 读取也失败: {e2}")
            
            # 方法3: 查看文件头部
            try:
                print("\\n查看文件头部信息...")
                with open(file_path, 'rb') as f:
                    header = f.read(200)
                print(f"文件头部(前200字节):")
                print(f"十六进制: {header.hex()}")
                print(f"ASCII (可打印字符): {''.join(chr(b) if 32 <= b <= 126 else '.' for b in header)}")
            except Exception as e3:
                print(f"✗ 读取文件头部失败: {e3}")

# 使用示例
if __name__ == "__main__":
    file_path = "/home/fuh/bike-main/video_sentence_fusion/k400_video_sims.pt"  # 修改为你的文件路径
    analyze_pt_file(file_path)