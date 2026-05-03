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
import threading
from collections import OrderedDict
import time
import gc
import psutil
from contextlib import contextmanager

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

class PerformanceMonitor:
    """性能监控类"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.cache_hits = 0
        self.cache_misses = 0
        self.lmdb_reads = 0
        self.total_time = 0.0
        self.lmdb_time = 0.0
        self.decode_time = 0.0
        
    def record_cache_hit(self):
        self.cache_hits += 1
        
    def record_cache_miss(self):
        self.cache_misses += 1
        
    def record_lmdb_read(self, duration):
        self.lmdb_reads += 1
        self.lmdb_time += duration
        
    def record_decode_time(self, duration):
        self.decode_time += duration
        
    def get_stats(self):
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total_requests if total_requests > 0 else 0
        return {
            'cache_hit_rate': hit_rate,
            'total_requests': total_requests,
            'lmdb_reads': self.lmdb_reads,
            'avg_lmdb_time': self.lmdb_time / max(1, self.lmdb_reads),
            'avg_decode_time': self.decode_time / max(1, self.lmdb_reads),
            'memory_usage_mb': psutil.Process().memory_info().rss / 1024 / 1024
        }

class LMDBManager:
    """优化的LMDB管理器 - 单例模式，避免重复连接"""
    _instances = {}
    _lock = threading.Lock()
    
    def __new__(cls, db_path):
        with cls._lock:
            if db_path not in cls._instances:
                cls._instances[db_path] = super().__new__(cls)
                cls._instances[db_path]._initialized = False
            return cls._instances[db_path]
    
    def __init__(self, db_path):
        if self._initialized:
            return
            
        self.db_path = db_path
        self.env = None
        self.txn_cache = {}  # worker_id -> transaction
        self.lock = threading.RLock()
        self._initialized = True
        self._init_lmdb()
    
    def _init_lmdb(self):
        """初始化LMDB环境"""
        try:
            lmdb_config = {
                'readonly': True,
                'lock': False,
                'readahead': True,
                'meminit': False,
                'max_readers': 1024,  # 增加读取器数量以支持多模态并发读取
                'map_size': 2**42,   # 4TB map size
                'max_dbs': 0,
            }
            
            self.env = lmdb.open(
                self.db_path, 
                subdir=os.path.isdir(self.db_path), 
                **lmdb_config
            )
            
            # 预加载元数据
            with self.env.begin(write=False) as txn:
                self.db_length = msgpack.loads(txn.get(b'__len__'))
                self.db_keys = msgpack.loads(txn.get(b'__keys__'))
                self.db_order = msgpack.loads(txn.get(b'__order__'))
                self.vlen_list = msgpack.loads(txn.get(b'__vlen__'))
                
            self.get_video_id = dict(zip(
                [i for i in self.db_order],
                ['%09d' % i for i in range(len(self.db_order))]
            ))
            
        except Exception as e:
            print(f"Failed to initialize LMDB {self.db_path}: {e}")
            raise
    
    def get_transaction(self):
        """获取当前worker的事务"""
        worker_id = self._get_worker_id()
        
        with self.lock:
            if worker_id not in self.txn_cache:
                try:
                    self.txn_cache[worker_id] = self.env.begin(write=False)
                except Exception as e:
                    print(f"Failed to create transaction for worker {worker_id}: {e}")
                    return None
                    
            return self.txn_cache[worker_id]
    
    def _get_worker_id(self):
        """获取当前worker ID"""
        if hasattr(torch.utils.data, 'get_worker_info'):
            worker_info = torch.utils.data.get_worker_info()
            return worker_info.id if worker_info is not None else 0
        return 0
    
    def read_video_data(self, video_name):
        """读取视频数据"""
        txn = self.get_transaction()
        if txn is None:
            return None
            
        try:
            video_key = self.get_video_id[video_name].encode('ascii')
            raw_data = txn.get(video_key)
            
            if raw_data is None:
                return None
                
            return msgpack.loads(raw_data, raw=True, strict_map_key=False)
        except Exception as e:
            print(f"Error reading video {video_name}: {e}")
            return None
    
    def __del__(self):
        """清理资源"""
        try:
            for txn in self.txn_cache.values():
                txn.abort()
            if self.env:
                self.env.close()
        except:
            pass

class SmartCache:
    """智能缓存系统 - 针对多模态优化"""
    def __init__(self, max_size=600, memory_limit_mb=4096):  # 增加缓存大小以支持多模态
        self.max_size = max_size
        self.memory_limit_mb = memory_limit_mb
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.size_tracker = {}  # 跟踪每个缓存项的大小
        self.total_size_mb = 0
        
    def _estimate_size(self, data):
        """估算数据大小（MB）"""
        if isinstance(data, list):
            # 估算视频帧列表的大小
            if len(data) > 0:
                # 假设每帧平均大小
                sample_size = len(data[0]) if hasattr(data[0], '__len__') else 1024*1024
                return len(data) * sample_size / (1024 * 1024)
        return 1  # 默认1MB
    
    def get(self, key):
        """获取缓存项"""
        with self.lock:
            if key in self.cache:
                # LRU: 移到末尾
                value = self.cache.pop(key)
                self.cache[key] = value
                return value
            return None
    
    def put(self, key, value):
        """存储缓存项"""
        value_size = self._estimate_size(value)
        
        with self.lock:
            # 检查是否需要清理空间
            while (len(self.cache) >= self.max_size or 
                   self.total_size_mb + value_size > self.memory_limit_mb):
                if not self.cache:
                    break
                # 移除最老的项
                old_key, old_value = self.cache.popitem(last=False)
                old_size = self.size_tracker.pop(old_key, 1)
                self.total_size_mb -= old_size
            
            self.cache[key] = value
            self.size_tracker[key] = value_size
            self.total_size_mb += value_size
    
    def clear(self):
        """清空缓存"""
        with self.lock:
            self.cache.clear()
            self.size_tracker.clear()
            self.total_size_mb = 0
    
    def get_stats(self):
        """获取缓存统计"""
        with self.lock:
            return {
                'size': len(self.cache),
                'memory_mb': self.total_size_mb,
                'max_size': self.max_size,
                'memory_limit_mb': self.memory_limit_mb
            }

class MultiModalVideoDataset(data.Dataset):
    """
    多模态视频数据集 - 在同一个batch中返回同一视频的i-frame、residual、mv数据
    """
    def __init__(self, root_path, list_file, labels_file, 
                 num_segments=1, new_length=1,
                 transform=None, random_shift=True, test_mode=False,
                 index_bias=1, dense_sample=False, test_clips=3,
                 num_sample=1, accumulate=True, 
                 iframe_db_path='', mv_db_path='', res_db_path='',
                 shot=None):

        # 原有参数设置
        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.seg_length = new_length
        self.transform = transform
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
        self.shot = shot
        
        # LMDB路径
        self.iframe_db_path = iframe_db_path
        self.mv_db_path = mv_db_path
        self.res_db_path = res_db_path
        
        # 归一化参数 - 为每个模态分别定义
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
        
        # **核心优化：初始化管理器和缓存**
        self.lmdb_managers = {}
        self.cache = SmartCache(max_size=800, memory_limit_mb=6144)  # 增加缓存以支持多模态
        self.performance_monitor = PerformanceMonitor()
        
        # 统计信息
        self.load_count = 0
        self.last_stats_print = time.time()
        
        self._init_lmdb_managers()
        self._parse_list()

    def _init_lmdb_managers(self):
        """初始化LMDB管理器"""
        try:
            if self.iframe_db_path:
                self.lmdb_managers['iframe'] = LMDBManager(self.iframe_db_path)
                print(f"Initialized iframe LMDB: {self.iframe_db_path}")
            if self.mv_db_path:
                self.lmdb_managers['mv'] = LMDBManager(self.mv_db_path)
                print(f"Initialized mv LMDB: {self.mv_db_path}")
            if self.res_db_path:
                self.lmdb_managers['residual'] = LMDBManager(self.res_db_path)
                print(f"Initialized residual LMDB: {self.res_db_path}")
            
            print(f"Successfully initialized LMDB managers for modalities: {list(self.lmdb_managers.keys())}")
        except Exception as e:
            print(f"Failed to initialize LMDB managers: {e}")
            raise

    def _load_video_data_optimized(self, video_name, modality):
        """优化的视频数据加载"""
        cache_key = f"{video_name}_{modality}"
        
        # 尝试从缓存获取
        cached_data = self.cache.get(cache_key)
        if cached_data is not None:
            self.performance_monitor.record_cache_hit()
            return cached_data
        
        self.performance_monitor.record_cache_miss()
        
        # 从LMDB加载
        start_time = time.time()
        manager = self.lmdb_managers.get(modality)
        if manager is None:
            print(f"No LMDB manager for modality: {modality}")
            return None
        
        video_data = manager.read_video_data(video_name)
        lmdb_duration = time.time() - start_time
        self.performance_monitor.record_lmdb_read(lmdb_duration)
        
        if video_data is not None:
            # 存入缓存
            self.cache.put(cache_key, video_data)
        
        return video_data

    def _load_frame_from_lmdb(self, video_name, frame_idx, modality):
        """优化的帧加载函数"""
        video_data = self._load_video_data_optimized(video_name, modality)
        
        if video_data is None:
            return None
            
        if frame_idx >= len(video_data):
            frame_idx = len(video_data) - 1
        
        try:
            decode_start = time.time()
            img = nparr_from_raw_rgb(video_data[frame_idx])
            decode_duration = time.time() - decode_start
            self.performance_monitor.record_decode_time(decode_duration)
            return img
        except Exception as e:
            print(f'Error processing frame {frame_idx} from video {video_name}: {e}')
            return None

    def _load_multimodal_frames(self, video_name, num_frames, seg_idx):
        """加载同一视频段的多模态帧数据"""
        results = {}
        modalities = ['iframe', 'mv', 'residual']
        
        for modality in modalities:
            if modality not in self.lmdb_managers:
                continue
            
            # 为每个模态计算正确的帧索引
            if not self.test_mode:
                gop_index, gop_pos = self._get_train_frame_index(num_frames, seg_idx, modality)
            else:
                gop_index, gop_pos = self._get_test_frame_index(num_frames, seg_idx, modality)
            
            frame_idx = gop_index * GOP_SIZE + gop_pos
            
            # 加载对应帧
            img = self._load_frame_from_lmdb(video_name, frame_idx, modality)
            
            if img is None:
                img = np.zeros((256, 256, 3), dtype=np.uint8)
            else:
                # 预处理帧
                if modality == 'mv':
                    img = clip_and_scale(img, 20)
                    img += 128
                    img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)
                elif modality == 'residual':
                    img += 128
                    img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)
            
            results[modality] = img
        
        return results


    def __getitem__(self, index):
        self.load_count += 1
        
        # 定期打印统计信息
        if self.load_count % 500 == 0 or time.time() - self.last_stats_print > 60:
            self._print_performance_stats()
            self.last_stats_print = time.time()
        
        # 选择视频
        if not self.test_mode:
            video_record = random.choice(self.video_list)
            video_name = video_record.path
            label = video_record.label
            num_frames = video_record.num_frames
        else:
            video_name = self.video_list[index].path
            label = self.video_list[index].label
            num_frames = self.video_list[index].num_frames

        # 为每个segment加载多模态帧
        all_frames = {'iframe': [], 'mv': [], 'residual': []}
        
        for seg in range(self.num_segments):
            # 为当前segment加载所有模态的帧
            multimodal_frames = self._load_multimodal_frames(video_name, num_frames, seg)
            
            # 将帧添加到对应的模态列表中
            for modality, frame in multimodal_frames.items():
                if modality in all_frames:
                    all_frames[modality].append(frame)
        
        # 处理每个模态的数据
        results = {}
        for modality, frames in all_frames.items():
            if not frames or modality not in self.lmdb_managers:  # 如果没有加载到数据或没有对应的LMDB，跳过
                continue
                
            # 应用transform
            transformed_frames = self.transform(frames)
            transformed_frames = np.array(transformed_frames)
            transformed_frames = np.transpose(transformed_frames, (0, 3, 1, 2))
            input_tensor = torch.from_numpy(transformed_frames).float() / 255.0

            # 应用归一化
            if modality == 'iframe':
                input_tensor = (input_tensor - self.input_mean) / self.input_std
            elif modality == 'residual':
                input_tensor = (input_tensor - 0.5) / self.input_std
            elif modality == 'mv':
                input_tensor = (input_tensor - 0.5)

            results[modality] = input_tensor

        return results, label

    def _print_performance_stats(self):
        """打印性能统计信息"""
        perf_stats = self.performance_monitor.get_stats()
        cache_stats = self.cache.get_stats()
        
        print(f"\n=== MultiModal Dataset Performance Stats (Load Count: {self.load_count}) ===")
        print(f"Cache Hit Rate: {perf_stats['cache_hit_rate']:.2%}")
        print(f"Total Requests: {perf_stats['total_requests']}")
        print(f"LMDB Reads: {perf_stats['lmdb_reads']}")
        print(f"Avg LMDB Time: {perf_stats['avg_lmdb_time']:.4f}s")
        print(f"Avg Decode Time: {perf_stats['avg_decode_time']:.4f}s")
        print(f"Cache Size: {cache_stats['size']}/{cache_stats['max_size']}")
        print(f"Cache Memory: {cache_stats['memory_mb']:.1f}/{cache_stats['memory_limit_mb']:.1f} MB")
        print(f"Process Memory: {perf_stats['memory_usage_mb']:.1f} MB")
        print("=" * 70)

    def get_performance_stats(self):
        """获取性能统计信息"""
        return {
            'performance': self.performance_monitor.get_stats(),
            'cache': self.cache.get_stats(),
            'load_count': self.load_count
        }

    def clear_cache(self):
        """清空缓存"""
        self.cache.clear()
        gc.collect()

    # 保持原有的其他方法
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
        
        # Few shot处理
        if self.shot:
            self._apply_few_shot_sampling()

    def _apply_few_shot_sampling(self):
        """应用few shot采样"""
        cls_dict = {}
        for item in self.video_list:
            if item.label not in cls_dict:
                cls_dict[item.label] = [item]
            else:
                cls_dict[item.label].append(item)
        
        select_vids = []
        K = self.shot
        for category, v in cls_dict.items():
            slice_items = random.sample(v, min(K, len(v)))
            select_vids.extend(slice_items)
        
        n_repeat = len(self.video_list) // len(select_vids)
        self.video_list = select_vids * n_repeat
        print(f'Few shot sampling: {len(select_vids)} videos selected, repeated {n_repeat} times')
    
    def _get_train_frame_index(self, num_frames, seg, representation):
        """获取训练时的帧索引 - 支持多模态"""
        seg_begin, seg_end = get_seg_range(num_frames, self.num_segments, seg,
                                        representation=representation)
        v_frame_idx = random.randint(seg_begin, seg_end - 1)
        return get_gop_pos(v_frame_idx, representation)

    def _get_test_frame_index(self, num_frames, seg, representation):
        """获取测试时的帧索引 - 支持多模态"""
        if representation in ['mv', 'residual']:
            num_frames -= 1

        seg_size = float(num_frames - 1) / self.num_segments
        v_frame_idx = int(np.round(seg_size * (seg + 0.5)))

        if representation in ['mv', 'residual']:
            v_frame_idx += 1

        return get_gop_pos(v_frame_idx, representation)

    def __len__(self):
        return len(self.video_list)

    def __del__(self):
        """清理资源"""
        try:
            self.cache.clear()
            # LMDB管理器会自动清理
        except:
            pass

# 自定义collate函数来处理多模态数据
def multimodal_collate_fn(batch):
    """
    自定义collate函数来处理多模态数据
    batch: list of (multimodal_dict, label)
    """
    multimodal_dicts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # 收集所有可用的模态
    available_modalities = set()
    for modal_dict in multimodal_dicts:
        available_modalities.update(modal_dict.keys())
    
    # 为每个模态创建batch
    batched_data = {}
    for modality in available_modalities:
        modality_data = []
        for modal_dict in multimodal_dicts:
            if modality in modal_dict:
                modality_data.append(modal_dict[modality])
            else:
                # 如果某个样本缺少某个模态，创建零张量
                # 这里需要根据实际数据形状调整
                dummy_shape = (8, 3, 224, 224)  # (num_segments, channels, height, width)
                modality_data.append(torch.zeros(dummy_shape))
        
        batched_data[modality] = torch.stack(modality_data, dim=0)
    
    labels = torch.tensor(labels, dtype=torch.long)
    
    return batched_data, labels