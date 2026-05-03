import torch
import torchvision
import torch.utils.data as data
import matplotlib.pyplot as plt
import os
import os.path
import numpy as np
from numpy.random import randint
import io
import pandas as pd
import random
from PIL import Image
import math
import copy
import msgpack
import lmdb
from io import BytesIO
from datetime import datetime

GOP_SIZE = 12

def pil_from_raw_rgb(raw):
    return Image.open(BytesIO(raw)).convert('RGB')

def nparr_from_raw_rgb(raw):
    return np.array(Image.open(BytesIO(raw)).convert('RGB'))

class VideoRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path(self):
        return self._data[0]

    @property
    def num_frames(self):
        return int(self._data[1])

    @property
    def label(self):
        return int(self._data[-1])


def clip_and_scale(img, size):
    return (img * (127.5 / size)).astype(np.int32)


def get_seg_range(n, num_segments, seg, representation):
    if representation in ['residual', 'mv']:
        n -= 1

    seg_size = float(n - 1) / num_segments
    seg_begin = int(np.round(seg_size * seg))
    seg_end = int(np.round(seg_size * (seg+1)))
    if seg_end == seg_begin:
        seg_end = seg_begin + 1

    if representation in ['residual', 'mv']:
        # Exclude the 0-th frame, because it's an I-frmae.
        return seg_begin + 1, seg_end + 1

    return seg_begin, seg_end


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

import threading
from collections import OrderedDict
import time

class Video_dataset(data.Dataset):
    def __init__(self, root_path, list_file, labels_file, 
                 num_segments=1, modality='iframe', new_length=1,
                 transform=None, random_shift=True, test_mode=False,
                 index_bias=1, dense_sample=False, test_clips=3,
                 num_sample=1, accumulate=True, 
                 iframe_db_path='', mv_db_path='', res_db_path='',
                 error_log_file=None):

        # 原有参数设置...
        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.modality = modality
        self.seg_length = new_length
        self.transform = transform  # 保留参数但不使用
        self.random_shift = random_shift
        self.test_mode = test_mode
        self.loop = False
        self.index_bias = index_bias
        self.labels_file = labels_file
        self.sample_range = 128
        self.dense_sample = dense_sample
        self.test_clips = test_clips
        self.num_sample = num_sample
        self.accumulate = accumulate
        self._input_size = 224
        
        self.iframe_db_path = iframe_db_path
        self.mv_db_path = mv_db_path
        self.res_db_path = res_db_path
        
        # **新增：错误统计和日志**
        self.error_log_file = error_log_file or f"video_loading_errors_{modality}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.failed_videos = set()  # 使用set避免重复记录
        self.error_stats = {
            'video_not_found': 0,
            'frame_load_failed': 0,
            'total_errors': 0
        }
        self.error_lock = threading.Lock()  # 线程安全的错误记录
        
        self.input_mean = torch.from_numpy(
            np.array([0.485, 0.456, 0.406]).reshape((1, 3, 1, 1))).float()
        self.input_std = torch.from_numpy(
            np.array([0.229, 0.224, 0.225]).reshape((1, 3, 1, 1))).float()

        if self.dense_sample:
            print('=> Using dense sample for the dataset...')
        if self.num_sample > 1:
            print('=> Using repeated augmentation...')

        if self.index_bias is None:
            self.index_bias = 1
        
        # **关键优化1: 多级缓存系统**
        self.video_cache = OrderedDict()  # LRU缓存
        self.cache_lock = threading.RLock()  # 线程安全
        self.max_cache_size = 200  # 缓存200个视频数据
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        
        # **关键优化2: 持久化事务连接**
        self.txn_cache = {}  # 每个worker维护自己的事务
        self.worker_id = None
        
        self._init_lmdb()
        self._parse_list()
        
        # 初始化错误日志文件
        self._init_error_log()

    def _init_error_log(self):
        """初始化错误日志文件"""
        try:
            with open(self.error_log_file, 'w', encoding='utf-8') as f:
                f.write(f"# Video Loading Error Log\n")
                f.write(f"# Dataset: {self.list_file}\n")
                f.write(f"# Modality: {self.modality}\n")
                f.write(f"# LMDB Path: {getattr(self, f'{self.modality}_db_path', 'Unknown')}\n")
                f.write(f"# Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Format: video_path | error_type | frame_idx | error_message\n")
                f.write("="*80 + "\n")
        except Exception as e:
            print(f"Warning: Could not initialize error log file {self.error_log_file}: {e}")

    def _log_error(self, video_name, error_type, frame_idx=None, error_msg=""):
        """线程安全的错误记录"""
        with self.error_lock:
            # 添加到失败视频集合
            self.failed_videos.add(video_name)
            
            # 更新统计
            self.error_stats[error_type] += 1
            self.error_stats['total_errors'] += 1
            
            # 写入日志文件
            try:
                with open(self.error_log_file, 'a', encoding='utf-8') as f:
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    frame_info = f"frame_{frame_idx}" if frame_idx is not None else "N/A"
                    f.write(f"{timestamp} | {video_name} | {self.modality}_LMDB | {error_type} | {frame_info} | {error_msg}\n")
            except Exception as e:
                print(f"Warning: Could not write to error log: {e}")

    def _init_lmdb(self):
        """优化的LMDB初始化 - 减少锁竞争"""
        lmdb_config = {
            'readonly': True,
            'lock': False,
            'readahead': True,
            'meminit': False,
            'max_readers': 256,  # 增加读取器数量
            'map_size': 2**41,   # 2TB map size
            'max_dbs': 0,
        }
        
        self.env_i = lmdb.open(self.iframe_db_path, 
                              subdir=os.path.isdir(self.iframe_db_path), **lmdb_config)
        self.env_m = lmdb.open(self.mv_db_path, 
                              subdir=os.path.isdir(self.mv_db_path), **lmdb_config)
        self.env_r = lmdb.open(self.res_db_path, 
                              subdir=os.path.isdir(self.res_db_path), **lmdb_config)
                             
        with self.env_i.begin(write=False) as txn:
            self.db_length = msgpack.loads(txn.get(b'__len__'))
            self.db_keys = msgpack.loads(txn.get(b'__keys__'))
            self.db_order = msgpack.loads(txn.get(b'__order__'))
            self.vlen_list = msgpack.loads(txn.get(b'__vlen__'))

        self.get_video_id = dict(zip([i for i in self.db_order],
                                     ['%09d' % i for i in range(len(self.db_order))]))

    def _get_worker_id(self):
        """获取当前worker ID"""
        if hasattr(torch.utils.data, 'get_worker_info'):
            worker_info = torch.utils.data.get_worker_info()
            return worker_info.id if worker_info is not None else 0
        return 0

    def _get_persistent_txn(self, modality):
        """获取持久化事务连接 - 减少事务创建开销"""
        worker_id = self._get_worker_id()
        cache_key = f"{modality}_{worker_id}"
        
        if cache_key not in self.txn_cache:
            if modality == 'iframe':
                env = self.env_i
            elif modality == 'mv':
                env = self.env_m
            elif modality == 'residual':
                env = self.env_r
            else:
                raise ValueError(f"Unknown modality: {modality}")
            
            # 创建持久化事务
            self.txn_cache[cache_key] = env.begin(write=False)
        
        return self.txn_cache[cache_key]

    def _load_video_data_optimized(self, video_name, modality):
        """优化的视频数据加载 - 智能缓存"""
        cache_key = f"{video_name}_{modality}"
        
        # 线程安全的缓存检查
        with self.cache_lock:
            if cache_key in self.video_cache:
                # LRU: 移到末尾
                video_data = self.video_cache.pop(cache_key)
                self.video_cache[cache_key] = video_data
                self.cache_hit_count += 1
                return video_data
            
            self.cache_miss_count += 1

        # 缓存未命中，从LMDB加载
        try:
            # 首先检查视频是否在数据库中
            if video_name not in self.get_video_id:
                error_msg = f"Video '{video_name}' not found in {modality}_LMDB database keys"
                self._log_error(video_name, 'video_not_found', error_msg=error_msg)
                return None
            
            txn = self._get_persistent_txn(modality)
            video_key = self.get_video_id[video_name].encode('ascii')
            raw_data = txn.get(video_key)
            
            if raw_data is None:
                error_msg = f"Video data for '{video_name}' is None in {modality}_LMDB"
                self._log_error(video_name, 'video_not_found', error_msg=error_msg)
                return None
            
            video_data = msgpack.loads(raw_data, raw=True, strict_map_key=False)
            
            # 线程安全的缓存更新
            with self.cache_lock:
                # LRU淘汰策略
                if len(self.video_cache) >= self.max_cache_size:
                    # 移除最老的条目
                    self.video_cache.popitem(last=False)
                
                self.video_cache[cache_key] = video_data
            
            return video_data
            
        except Exception as e:
            error_msg = f"Exception loading video '{video_name}' from {modality}_LMDB: {str(e)}"
            self._log_error(video_name, 'video_not_found', error_msg=error_msg)
            return None

    def _load_frame_from_lmdb(self, video_name, frame_idx, modality):
        """优化的帧加载函数"""
        video_data = self._load_video_data_optimized(video_name, modality)
        
        if video_data is None:
            return None
            
        if frame_idx >= len(video_data):
            frame_idx = len(video_data) - 1
        
        try:
            img = nparr_from_raw_rgb(video_data[frame_idx])
            return img
        except Exception as e:
            error_msg = f"Failed to decode frame {frame_idx} from {modality}_LMDB: {str(e)}"
            self._log_error(video_name, 'frame_load_failed', frame_idx, error_msg)
            return None

    def __getitem__(self, index):
        if not self.test_mode:
            video_record = random.choice(self.video_list)
            video_name = video_record.path
            label = video_record.label
            num_frames = video_record.num_frames
        else:
            video_name = self.video_list[index].path
            label = self.video_list[index].label
            num_frames = self.video_list[index].num_frames

        frames = []
        video_has_error = False
        
        for seg in range(self.num_segments):
            if not self.test_mode:
                gop_index, gop_pos = self._get_train_frame_index(num_frames, seg)
            else:
                gop_index, gop_pos = self._get_test_frame_index(num_frames, seg)

            frame_idx = gop_index * GOP_SIZE + gop_pos
            
            img = self._load_frame_from_lmdb(video_name, frame_idx, self.modality)
            
            if img is None:
                video_has_error = True
                # 创建占位符图像
                img = np.zeros((256, 256, 2)) if self.modality == 'mv' else np.zeros((256, 256, 3))
            else:
                if self.modality == 'mv':
                    img = clip_and_scale(img, 20)
                    img += 128
                    img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)
                elif self.modality == 'residual':
                    img += 128
                    img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)

            frames.append(img)

        # **移除transform处理，直接处理numpy数组**
        frames = np.array(frames)  # shape: (num_segments, H, W, C)
        frames = np.transpose(frames, (0, 3, 1, 2))  # shape: (num_segments, C, H, W)
        input = torch.from_numpy(frames).float() / 255.0

        if self.modality == 'iframe':
            input = (input - self.input_mean) / self.input_std
        elif self.modality == 'residual':
            input = (input - 0.5) / self.input_std
        elif self.modality == 'mv':
            input = (input - 0.5)

        return input, label

    def get_cache_stats(self):
        """获取缓存统计信息"""
        total_requests = self.cache_hit_count + self.cache_miss_count
        hit_rate = self.cache_hit_count / total_requests if total_requests > 0 else 0
        return {
            'cache_size': len(self.video_cache),
            'hit_rate': hit_rate,
            'total_requests': total_requests
        }

    def get_error_stats(self):
        """获取错误统计信息"""
        return {
            'failed_videos_count': len(self.failed_videos),
            'failed_videos': list(self.failed_videos),
            'error_stats': self.error_stats.copy(),
            'error_log_file': self.error_log_file
        }

    def save_failed_videos_list(self, output_file=None):
        """保存失败视频列表到文件"""
        if output_file is None:
            output_file = f"failed_videos_{self.modality}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"# Failed Videos List\n")
                f.write(f"# Dataset: {self.list_file}\n")
                f.write(f"# Modality: {self.modality}\n")
                f.write(f"# Total Failed Videos: {len(self.failed_videos)}\n")
                f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*50 + "\n")
                
                for video_name in sorted(self.failed_videos):
                    f.write(f"{video_name}\n")
                    
            print(f"Failed videos list saved to: {output_file}")
            return output_file
        except Exception as e:
            print(f"Error saving failed videos list: {e}")
            return None

    def __del__(self):
        """清理持久化事务并保存错误统计"""
        # 保存最终的错误统计
        try:
            with open(self.error_log_file, 'a', encoding='utf-8') as f:
                f.write("="*80 + "\n")
                f.write(f"# Final Statistics:\n")
                f.write(f"# Total Failed Videos: {len(self.failed_videos)}\n")
                f.write(f"# Video Not Found Errors: {self.error_stats['video_not_found']}\n")
                f.write(f"# Frame Load Failed Errors: {self.error_stats['frame_load_failed']}\n")
                f.write(f"# Total Errors: {self.error_stats['total_errors']}\n")
                f.write(f"# End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        except:
            pass
            
        # 清理持久化事务
        for txn in self.txn_cache.values():
            try:
                txn.abort()
            except:
                pass

    # 其他方法保持不变...
    @property
    def total_length(self):
        return self.num_segments * self.seg_length
    
    @property
    def classes(self):
        classes_all = pd.read_csv(self.labels_file)
        return classes_all.values.tolist()
    
    def _parse_list(self):
        tmp = [x.strip().split(' ') for x in open(self.list_file)]
        if len(tmp[0]) == 3:
            if not self.test_mode:
                tmp = [item for item in tmp if int(item[1]) >= 8]
        self.video_list = [VideoRecord(item) for item in tmp]
        print('video number:%d' % (len(self.video_list)))

    def _get_train_frame_index(self, num_frames, seg):
        seg_begin, seg_end = get_seg_range(num_frames, self.num_segments, seg,
                                                 representation=self.modality)
        v_frame_idx = random.randint(seg_begin, seg_end - 1)
        return get_gop_pos(v_frame_idx, self.modality)

    def _get_test_frame_index(self, num_frames, seg):
        if self.modality in ['mv', 'residual']:
            num_frames -= 1
        seg_size = float(num_frames - 1) / self.num_segments
        v_frame_idx = int(np.round(seg_size * (seg + 0.5)))
        if self.modality in ['mv', 'residual']:
            v_frame_idx += 1
        return get_gop_pos(v_frame_idx, self.modality)

    def __len__(self):
        return len(self.video_list)



if __name__ == '__main__':
    print("=" * 60)
    print("开始测试验证数据集...")
    print("=" * 60)
    
    # 测试验证数据 - 不使用transform
    test_data = Video_dataset(
        root_path='/datasets/hmdb51/mpeg4_videos',
        list_file='/mnt/data/K400_lmdb/annotation_file/kinetics400_train.txt',
        labels_file='/home/fuh/BIKE-main/lists/k400/kinetics_400_labels.csv', 
        num_segments=12,
        modality='iframe', 
        transform=None,  # 不使用transform
        random_shift=True,
        test_mode=True,
        iframe_db_path='/mnt/data/K400_lmdb/kinetics400_train_compressed_frames.lmdb',
        mv_db_path='/mnt/data/K400_lmdb/kinetics400_train_compressed_mvs.lmdb',
        res_db_path='/mnt/data/K400_lmdb/kinetics400_train_compressed_residuals.lmdb',
        error_log_file='test_dataset_errors.txt'  # 指定错误日志文件
    )
    
    print(f"验证集视频数量 (来自txt文件): {len(test_data.video_list)}")
    print(f"LMDB数据库长度: {test_data.db_length}")
    print(f"错误日志文件: {test_data.error_log_file}")
    
    # 统计加载错误
    print("\n" + "=" * 60)
    print("开始统计加载错误...")
    print("=" * 60)
    
    success_count = 0
    error_count = 0
    
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    
    try:
        for i, (inputs, labels) in enumerate(test_loader):
            success_count += 1
            if i % 20 == 0:
                print(f"已处理 {i+1} 个样本，输入形状: {inputs.shape}")
                
    except Exception as e:
        print(f"在第 {i+1} 个样本时发生异常: {e}")
        import traceback
        traceback.print_exc()
        error_count += 1
    
    print(f"\n加载统计:")
    print(f"成功处理: {success_count}")
    print(f"异常中断: {error_count}")
    
    # 获取错误统计
    error_stats = test_data.get_error_stats()
    print(f"\n错误统计:")
    print(f"失败视频数量: {error_stats['failed_videos_count']}")
    print(f"视频未找到错误: {error_stats['error_stats']['video_not_found']}")
    print(f"帧加载失败错误: {error_stats['error_stats']['frame_load_failed']}")
    print(f"总错误数: {error_stats['error_stats']['total_errors']}")
    
    # 保存失败视频列表
    failed_list_file = test_data.save_failed_videos_list('failed_test_videos.txt')
    
    # 获取缓存统计
    cache_stats = test_data.get_cache_stats()
    print(f"\n缓存统计:")
    print(f"缓存大小: {cache_stats['cache_size']}")
    print(f"缓存命中率: {cache_stats['hit_rate']:.2%}")
    print(f"总请求数: {cache_stats['total_requests']}")
    
    print(f"\n详细错误日志已保存到: {test_data.error_log_file}")
    if failed_list_file:
        print(f"失败视频列表已保存到: {failed_list_file}")
