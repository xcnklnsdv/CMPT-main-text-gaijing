

import os
import sys
import torch
import argparse
import pandas as pd
import time
from tqdm import tqdm

# 确保coviar模块可以被找到
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from coviar import load, get_num_frames
from video import Video_dataset  # 使用您提供的Video_dataset类
import traceback
import logging
logging.basicConfig(filename='debug.log', level=logging.DEBUG, 
                   format='%(asctime)s - %(levelname)s - %(message)s')



def check_dataset_integrity(args):
    """检查数据集中所有视频的完整性"""
    
    # 创建错误日志文件
    error_log_path = os.path.join(args.output_dir, f"error_log_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化错误记录列表
    error_records = []
    
    # 创建数据集对象
    dataset = Video_dataset(
        root_path=args.data_path,
        list_file=args.list_file,
        labels_file=args.labels_file,
        num_segments=args.num_segments,
        modality=args.modality,
        transform=lambda x: x,  # 简单的恒等变换，我们只需要检查加载是否成功
        test_mode=False,
        accumulate=args.accumulate
    )
    
    print(f"开始检查数据集，共 {len(dataset)} 个视频...")
    
    # 遍历数据集中的每个视频
    for idx in tqdm(range(len(dataset.video_list))):
        video_record = dataset.video_list[idx]
        video_path = os.path.join(args.data_path, video_record.path)
        num_frames = video_record.num_frames
        
        # 检查每个视频的每个分段
        for seg in range(args.num_segments):
            # 获取GOP索引和位置
            try:
                gop_index, gop_pos = dataset._get_train_frame_index(num_frames, seg)
            except Exception as e:
                error_records.append({
                    'video_path': video_path,
                    'error_type': 'Frame_Index_Error',
                    'gop_index': 'N/A',
                    'gop_pos': 'N/A',
                    'error_message': str(e)
                })
                continue
                
            # 根据模态确定representation_idx
            if args.modality == 'mv':
                representation_idx = 1
            elif args.modality == 'residual':
                representation_idx = 2
            else:  # iframe
                representation_idx = 0
          
            # 尝试加载帧
            try:
                logging.debug(f"尝试加载视频: {video_path}, gop_index: {gop_index}, gop_pos: {gop_pos}")
                img = load(video_path, gop_index, gop_pos, representation_idx, args.accumulate)
                
                # 检查返回是否为None
                if img is None:
                    error_records.append({
                        'video_path': video_path,
                        'error_type': 'Load_Returned_None',
                        'gop_index': gop_index,
                        'gop_pos': gop_pos,
                        'error_message': 'load函数返回None'
                    })
            except SystemError as se:
                error_records.append({
                    'video_path': video_path,
                    'error_type': 'SystemError',
                    'gop_index': gop_index,
                    'gop_pos': gop_pos,
                    'error_message': str(se)
                })
            except Exception as e:
                error_records.append({
                    'video_path': video_path,
                    'error_type': 'OtherError',
                    'gop_index': gop_index,
                    'gop_pos': gop_pos,
                    'error_message': str(e)
                })
            except Exception as e:
                error_msg = traceback.format_exc()
                logging.error(f"处理视频时出错: {video_path}\n{error_msg}")
                error_records.append({
                    'video_path': video_path,
                    'error_type': type(e).__name__,
                    'gop_index': gop_index,
                    'gop_pos': gop_pos,
                    'error_message': str(e) + "\n" + error_msg
                })
        
        # 每100个视频保存一次错误日志，避免意外中断导致数据丢失
        if (idx + 1) % 100 == 0 and error_records:
            temp_df = pd.DataFrame(error_records)
            temp_df.to_csv(error_log_path, index=False, mode='a', header=not os.path.exists(error_log_path))
            print(f"已检查 {idx + 1}/{len(dataset)} 个视频，发现 {len(error_records)} 个错误")
            error_records = []  # 清空已保存的错误记录
    
    # 保存剩余的错误记录
    if error_records:
        temp_df = pd.DataFrame(error_records)
        temp_df.to_csv(error_log_path, index=False, mode='a', header=not os.path.exists(error_log_path))
    
    # 读取并汇总所有错误
    if os.path.exists(error_log_path):
        full_error_df = pd.read_csv(error_log_path)
        error_summary = full_error_df.groupby(['video_path', 'error_type']).size().reset_index(name='count')
        summary_path = os.path.join(args.output_dir, f"error_summary_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        error_summary.to_csv(summary_path, index=False)
        
        print(f"\n检查完成！共发现 {len(full_error_df)} 个错误，涉及 {len(error_summary)} 个视频文件。")
        print(f"详细错误日志已保存至: {error_log_path}")
        print(f"错误摘要已保存至: {summary_path}")
    else:
        print("\n检查完成！未发现任何错误。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='视频数据集完整性检查工具')
    parser.add_argument('--data_path', type=str, required=True, help='数据集根目录')
    parser.add_argument('--list_file', type=str, required=True, help='数据集列表文件')
    parser.add_argument('--labels_file', type=str, required=True, help='标签文件')
    parser.add_argument('--output_dir', type=str, default='./dataset_check_results', help='输出目录')
    parser.add_argument('--modality', type=str, default='iframe', choices=['iframe', 'mv', 'residual'], help='数据模态')
    parser.add_argument('--num_segments', type=int, default=12, help='分段数量')
    parser.add_argument('--accumulate', action='store_true', help='是否累积')
    
    args = parser.parse_args()
    
    check_dataset_integrity(args)
