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
import json
import pickle
from io import BytesIO

GOP_SIZE = 12

def pil_from_raw_rgb(raw_bytes):
    """从原始字节数据创建PIL图像"""
    return Image.open(BytesIO(raw_bytes)).convert('RGB')

def nparr_from_raw_rgb(raw_bytes):
    """从原始字节数据创建numpy数组"""
    return np.array(Image.open(BytesIO(raw_bytes)).convert('RGB'))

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


class Video_dataset(data.Dataset):
    # modality='iframe' 'mv' 'residual'
    def __init__(self, root_path, list_file, labels_file, 
                 num_segments=1, modality='iframe', new_length=1,
                 transform=None, random_shift=True, test_mode=False,
                 index_bias=1, dense_sample=False, test_clips=3,
                 num_sample=1, accumulate=True, 
                 local_data_path=''):

        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.modality = modality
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
        
        # 本地数据路径
        self.local_data_path = local_data_path
        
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
        
        # 定义文件前缀映射
        self.modality_prefix = {
            'iframe': 'iframe',
            'mv': 'mv', 
            'residual': 'residual'
        }
        
        # 初始化本地数据索引
        self._init_local_data()
        self._parse_list()

    def _init_local_data(self):
        """初始化本地数据索引"""
        print(f"=== 初始化本地数据: {self.local_data_path} ===")
        
        # 加载索引文件
        index_pkl_path = os.path.join(self.local_data_path, 'index.pkl')
        index_json_path = os.path.join(self.local_data_path, 'index.json')
        
        if os.path.exists(index_pkl_path):
            with open(index_pkl_path, 'rb') as f:
                index_data = pickle.load(f)
        elif os.path.exists(index_json_path):
            with open(index_json_path, 'r') as f:
                index_data = json.load(f)
        else:
            print("警告: 未找到索引文件，将扫描目录结构")
            index_data = self._scan_directory_structure()
        
        # 使用frames的元数据作为主要参考
        if 'frames' in index_data:
            self.db_order = index_data['frames']['db_order']
            self.db_length = index_data['frames']['db_length']
            self.vlen_list = index_data['frames']['vlen_list']
        else:
            # 如果没有索引文件，扫描目录
            self.db_order, self.vlen_list = self._scan_videos()
            self.db_length = sum(self.vlen_list)
        
        print(f"本地数据统计:")
        print(f"  - 视频数量: {len(self.db_order)}")
        print(f"  - 总帧数: {self.db_length}")
        
        # 创建视频名到路径的映射
        self.video_path_map = {}
        for video_name in self.db_order:
            class_name, video_id = self._parse_video_name(video_name)
            video_dir = os.path.join(self.local_data_path, class_name, video_id)
            if os.path.exists(video_dir):
                self.video_path_map[video_name] = video_dir

    def _parse_video_name(self, video_name):
        """解析视频名称，分离类别和视频ID"""
        if '/' in video_name:
            class_name, video_id = video_name.split('/', 1)
        else:
            # 如果没有'/'，尝试其他分隔符
            parts = video_name.split('_', 1)
            if len(parts) >= 2:
                class_name = parts[0]
                video_id = '_'.join(parts[1:])
            else:
                class_name = 'unknown'
                video_id = video_name
        return class_name, video_id

    def _scan_directory_structure(self):
        """扫描目录结构获取视频信息"""
        print("扫描目录结构...")
        db_order = []
        
        for class_name in os.listdir(self.local_data_path):
            class_path = os.path.join(self.local_data_path, class_name)
            if not os.path.isdir(class_path):
                continue
                
            for video_id in os.listdir(class_path):
                video_path = os.path.join(class_path, video_id)
                if not os.path.isdir(video_path):
                    continue
                    
                # 构造视频名称
                video_name = f"{class_name}/{video_id}"
                db_order.append(video_name)
        
        return {'frames': {'db_order': db_order}}

    def _scan_videos(self):
        """扫描视频并获取帧数信息"""
        db_order = []
        vlen_list = []
        
        for class_name in os.listdir(self.local_data_path):
            class_path = os.path.join(self.local_data_path, class_name)
            if not os.path.isdir(class_path):
                continue
                
            for video_id in os.listdir(class_path):
                video_path = os.path.join(class_path, video_id)
                if not os.path.isdir(video_path):
                    continue
                    
                # 计算帧数
                frame_count = 0
                prefix = self.modality_prefix[self.modality]
                for filename in os.listdir(video_path):
                    if filename.startswith(f"{prefix}_") and filename.endswith('.raw'):
                        frame_count += 1
                
                if frame_count > 0:
                    video_name = f"{class_name}/{video_id}"
                    db_order.append(video_name)
                    vlen_list.append(frame_count)
        
        return db_order, vlen_list

    @property
    def total_length(self):
        return self.num_segments * self.seg_length
    
    @property
    def classes(self):
        classes_all = pd.read_csv(self.labels_file)
        return classes_all.values.tolist()
    
    def _parse_list(self):
        # check the frame number is large >3:  查看训练集和验证集视频数量并输出
        tmp = [x.strip().split(' ') for x in open(self.list_file)]
        if len(tmp[0]) == 3:  # skip remove_missin for decording "raw_video label" type dataset_config
            if not self.test_mode:
                tmp = [item for item in tmp if int(item[1]) >= 8]
        
        self.video_list = [VideoRecord(item) for item in tmp]
        print('video number:%d' % (len(self.video_list)))

    def _get_train_frame_index(self, num_frames, seg):
        # Compute the range of the segment.
        seg_begin, seg_end = get_seg_range(num_frames, self.num_segments, seg,
                                                 representation=self.modality)

        # Sample one frame from the segment.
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

    def _load_frame_from_local(self, video_name, frame_idx, modality):
        """从本地文件加载指定帧"""
        if video_name not in self.video_path_map:
            print(f"警告: 视频 {video_name} 不存在")
            return None
            
        video_dir = self.video_path_map[video_name]
        prefix = self.modality_prefix[modality]
        
        # 构造文件路径
        frame_filename = f"{prefix}_{frame_idx:06d}.raw"
        frame_path = os.path.join(video_dir, frame_filename)
        
        try:
            if not os.path.exists(frame_path):
                # 如果指定帧不存在，尝试找最后一帧
                available_frames = []
                for filename in os.listdir(video_dir):
                    if filename.startswith(f"{prefix}_") and filename.endswith('.raw'):
                        frame_num = int(filename.split('_')[1].split('.')[0])
                        available_frames.append(frame_num)
                
                if available_frames:
                    frame_idx = max(available_frames)
                    frame_filename = f"{prefix}_{frame_idx:06d}.raw"
                    frame_path = os.path.join(video_dir, frame_filename)
                else:
                    print(f"警告: 视频 {video_name} 没有 {modality} 帧")
                    return None
            
            # 读取原始数据
            with open(frame_path, 'rb') as f:
                raw_data = f.read()
            
            if modality == 'iframe':
                # 对于iframe，原始数据是图像字节流
                img = nparr_from_raw_rgb(raw_data)
            else:
                # 对于mv和residual，原始数据也是图像字节流
                img = nparr_from_raw_rgb(raw_data)
            
            return img
            
        except Exception as e:
            print(f'Error loading frame {frame_idx} from video {video_name}: {e}')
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
        for seg in range(self.num_segments):

            if not self.test_mode:
                gop_index, gop_pos = self._get_train_frame_index(num_frames, seg)
            else:
                gop_index, gop_pos = self._get_test_frame_index(num_frames, seg)

            # 计算实际的帧索引
            frame_idx = gop_index * GOP_SIZE + gop_pos
            
            # 从本地文件加载帧
            img = self._load_frame_from_local(video_name, frame_idx, self.modality)
            
            if img is None:
                print('Error: loading video %s frame %d failed.' % (video_name, frame_idx))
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

        frames = self.transform(frames)
        frames = np.array(frames)
        frames = np.transpose(frames, (0, 3, 1, 2))
        input = torch.from_numpy(frames).float() / 255.0

        if self.modality == 'iframe':
            input = (input - self.input_mean) / self.input_std
        elif self.modality == 'residual':
            input = (input - 0.5) / self.input_std
        elif self.modality == 'mv':
            input = (input - 0.5)

        return input, label

    def __len__(self):
        return len(self.video_list)

  
if __name__ == '__main__':
    transform_train = None
    train_data = Video_dataset(
        root_path='/datasets/hmdb51/mpeg4_videos',  # 这个参数现在不使用，但保持兼容性
        list_file='lists/hmdb51/train_rgb_split_1.txt',
        labels_file='lists/hmdb51/hmdb51_labels.csv', 
        num_segments=12,
        modality='iframe', 
        transform=transform_train, 
        random_shift=True,
        local_data_path='/mnt/data/K400_frame/train'  # 本地数据路径
    )
    data_loader = torch.utils.data.DataLoader(train_data, batch_size=8, shuffle=True)

    for i, inputs in enumerate(data_loader):
        pass
