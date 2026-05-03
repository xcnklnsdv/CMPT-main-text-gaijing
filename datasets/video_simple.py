import torch
import torchvision
import torch.utils.data as data
import decord
import matplotlib.pyplot as plt
import os
import os.path
import numpy as np
from numpy.random import randint
import io
import sys
import pandas as pd
import random
from PIL import Image
import math
import copy
from coviar import get_num_frames
from coviar import load
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Coviar.transforms import color_aug

GOP_SIZE = 12

def clip_and_scale(img, size):
    return (img * (127.5 / size)).astype(np.int32)

def get_gop_pos(frame_idx, representation):
    gop_index = frame_idx // GOP_SIZE
    gop_pos = frame_idx % GOP_SIZE
    if representation in ['residual', 'mv']:
        if gop_pos == 0:
            gop_index -= 1
            gop_pos = GOP_SIZE - 1
    else:
        gop_pos = 0
    return gop_index, gop_pos

def test_specific_video(video_path):
    print("\n===== 开始测试指定视频 =====")
    print(f"视频路径: {video_path}")
    
    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 文件不存在 - {video_path}")
        return False
    
    print(f"文件存在，大小: {os.path.getsize(video_path) / (1024*1024):.2f} MB")
    
    # 尝试使用 OpenCV 打开视频
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("错误: OpenCV 无法打开视频文件")
        else:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"OpenCV 读取成功: {width}x{height}, {fps} fps, {frame_count} 帧")
            
            # 尝试读取第一帧
            ret, frame = cap.read()
            if not ret:
                print("错误: OpenCV 无法读取第一帧")
            else:
                print("OpenCV 成功读取第一帧")
            cap.release()
    except Exception as e:
        print(f"OpenCV 测试异常: {e}")
    
    # 尝试使用 decord 打开视频
    try:
        vr = decord.VideoReader(video_path)
        print(f"Decord 读取成功: {len(vr)} 帧")
        frame = vr[0].asnumpy()
        print(f"Decord 成功读取第一帧，形状: {frame.shape}")
    except Exception as e:
        print(f"Decord 测试异常: {e}")
    
    # 测试 coviar 的 get_num_frames 函数
    try:
        num_frames = get_num_frames(video_path)
        print(f"coviar.get_num_frames 结果: {num_frames}")
        if num_frames <= 0:
            print("警告: get_num_frames 返回了无效的帧数")
    except Exception as e:
        print(f"get_num_frames 测试异常: {e}")
    
    # 测试 coviar 的 load 函数 - 测试不同的表示方式
    representations = [
        (0, "iframe"), 
        (1, "mv"), 
        (2, "residual")
    ]
    
    print("\n===== 测试不同的 GOP 和表示方式 =====")
    
    # 假设视频至少有 2 个 GOP
    max_gop_to_test = 2
    
    for rep_idx, rep_name in representations:
        print(f"\n测试表示方式: {rep_name} (索引: {rep_idx})")
        
        for gop_index in range(max_gop_to_test):
            # 对于 iframe，我们只需要测试 gop_pos=0
            # 对于 mv 和 residual，我们可以测试不同的 gop_pos
            max_pos = 1 if rep_name == "iframe" else min(GOP_SIZE, 3)  # 限制测试数量
            
            for gop_pos in range(max_pos):
                if rep_name in ["mv", "residual"] and gop_pos == 0:
                    # 对于 mv 和 residual，gop_pos=0 是无效的（这是 I-frame）
                    continue
                    
                print(f"  测试 GOP 索引: {gop_index}, GOP 位置: {gop_pos}")
                
                try:
                    # 测试 accumulate=True
                    img = load(video_path, gop_index, gop_pos, rep_idx, True)
                    
                    if img is None:
                        print(f"  错误: load 返回 None (accumulate=True)")
                    else:
                        print(f"  成功: load 返回形状 {img.shape} (accumulate=True)")
                        
                        # 检查图像数据是否有效
                        if np.isnan(img).any():
                            print("  警告: 图像包含 NaN 值")
                        if np.isinf(img).any():
                            print("  警告: 图像包含无穷值")
                            
                        # 显示基本统计信息
                        print(f"  图像统计: min={img.min():.2f}, max={img.max():.2f}, mean={img.mean():.2f}")
                        
                except Exception as e:
                    print(f"  异常 (accumulate=True): {e}")
                
                try:
                    # 测试 accumulate=False
                    img = load(video_path, gop_index, gop_pos, rep_idx, False)
                    
                    if img is None:
                        print(f"  错误: load 返回 None (accumulate=False)")
                    else:
                        print(f"  成功: load 返回形状 {img.shape} (accumulate=False)")
                except Exception as e:
                    print(f"  异常 (accumulate=False): {e}")
    
    print("\n===== 测试完成 =====")
    return True

if __name__ == '__main__':
    # 指定要测试的视频文件
    video_path = "/mnt/data/CKinetics/train_256/golf_putting/VBfdX376vUw_000105_000115.mp4"
    test_specific_video(video_path)
