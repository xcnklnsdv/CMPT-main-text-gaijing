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
import pandas as pd
import random
from PIL import Image
import math
import copy
from coviar import get_num_frames
from coviar import load
import sys
sys.path.append('/home/fuh/BIKE-main')
from Coviar.transforms import color_aug

GOP_SIZE = 12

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

# 全局锁
coviar_lock = threading.Lock()

class Video_dataset(data.Dataset):
    # modality='RGB' 'iframe' 'mv' 'res' 'videos' 'compress'
    def __init__(self, root_path, list_file, labels_file, 
                 num_segments=1, modality='RGB', new_length=1,
                 image_tmpl='img_{:05d}.jpg', transform=None,
                 random_shift=True, test_mode=False,
                 index_bias=1, dense_sample=False, test_clips=3,
                 num_sample=1, accumulate = True):

        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.modality = modality
        self.seg_length = new_length
        self.image_tmpl = image_tmpl
        self.transform = transform
        self.random_shift = random_shift
        self.test_mode = test_mode
        self.loop=False
        self.index_bias = index_bias
        self.labels_file = labels_file
        self.sample_range = 128
        self.dense_sample = dense_sample  # using dense sample as I3D
        self.test_clips = test_clips
        self.num_sample = num_sample
        self.accumulate = accumulate
        self._input_size =224
        
        self.input_mean = torch.from_numpy(
            np.array([0.485, 0.456, 0.406]).reshape((1, 3, 1, 1))).float()
        self.input_std = torch.from_numpy(
            np.array([0.229, 0.224, 0.225]).reshape((1, 3, 1, 1))).float()

        if self.dense_sample:
            print('=> Using dense sample for the dataset...')
        if self.num_sample > 1:
            print('=> Using repeated augmentation...')

        if self.index_bias is None:
            if self.image_tmpl == "frame{:d}.jpg":
                self.index_bias = 0
            else:
                self.index_bias = 1
        self._parse_list()


    @property
    def total_length(self):
        return self.num_segments * self.seg_length
    
    @property
    def classes(self):
        classes_all = pd.read_csv(self.labels_file)
        return classes_all.values.tolist()
    
    def _parse_list(self):
        if self.modality in ['RGB', 'video']:
            # check the frame number is large >3:  查看训练集和验证集视频数量并输出
            tmp = [x.strip().split(' ') for x in open(self.list_file)]
            if len(tmp[0]) == 3: # skip remove_missin for decording "raw_video label" type dataset_config
                if not self.test_mode:
                    tmp = [item for item in tmp if int(item[1]) >= 8]
            self.video_list = [VideoRecord(item) for item in tmp]
            print('video number:%d' % (len(self.video_list)))
        elif self.modality in ['iframe', 'mv', 'residual']:
            # check the frame number is large >3:  查看训练集和验证集视频数量并输出
            tmp = [x.strip().split(' ') for x in open(self.list_file)]
            if len(tmp[0]) == 3:  # skip remove_missin for decording "raw_video label" type dataset_config
                if not self.test_mode:
                    tmp = [item for item in tmp if int(item[1]) >= 8]
            tmp = [(item[0] + '.mp4', item[1], item[2] if len(item) > 2 else None) for item in tmp]

            self.video_list = [VideoRecord(item) for item in tmp]
            print('video number:%d' % (len(self.video_list)))

    def _sample_indices(self, video_list):
        if self.dense_sample:
            sample_pos = max(1, 1 + len(video_list) - self.sample_range)
            interval = self.sample_range // self.num_segments
            start_idx = 0 if sample_pos == 1 else np.random.randint(0, sample_pos - 1)
            base_offsets = np.arange(self.num_segments) * interval
            offsets = (base_offsets + start_idx) % len(video_list)
            return np.array(offsets) + self.index_bias
        else:
            # 取num_segments帧
            seg_size = float(len(video_list) - 1) / self.num_segments
            offsets = []
            for i in range(self.num_segments):
                start = int(np.round(seg_size * i))
                end = int(np.round(seg_size * (i + 1)))
                offsets.append(random.randint(start, end))
            return np.array(offsets) + self.index_bias

    def _get_val_indices(self, video_list):
        if self.dense_sample:
            sample_pos = max(1, 1 + len(video_list) - self.sample_range)
            t_stride = self.sample_range // self.num_segments
            start_idx = 0 if sample_pos == 1 else np.random.randint(0, sample_pos - 1)
            offsets = [(idx * t_stride + start_idx) % len(video_list) for idx in range(self.num_segments)]
            return np.array(offsets) + self.index_bias
        else:
            tick = len(video_list) / float(self.num_segments)
            offsets = [int(tick * x) % len(video_list) for x in range(self.num_segments)]
            return np.array(offsets) + self.index_bias


    def _get_test_indices(self, video_list):
        if self.dense_sample:
            # multi-clip for dense sampling
            num_clips = self.test_clips
            sample_pos = max(0, len(video_list) - self.sample_range)
            interval = self.sample_range // self.num_segments
            start_list = [clip_idx * math.floor(sample_pos / (num_clips -1)) for clip_idx in range(num_clips)]
            base_offsets = np.arange(self.num_segments) * interval
            offsets = []
            for start_idx in start_list:
                offsets.extend((base_offsets + start_idx) % len(video_list))
            return np.array(offsets) + self.index_bias
        else:
            # multi-clip for uniform sampling
            num_clips = self.test_clips
            tick = len(video_list) / float(self.num_segments)
            start_list = np.linspace(0, tick - 1, num=num_clips, dtype=int)
            offsets = []
            for start_idx in start_list.tolist():
                offsets += [
                    int(start_idx + tick * x) % len(video_list)
                    for x in range(self.num_segments)
                ]
            return np.array(offsets) + self.index_bias


    def _decord_decode(self, video_path):
        try:
            container = decord.VideoReader(video_path)
        except Exception as e:
            print("Failed to decode {} with exception: {}".format(
                video_path, e))
            return None
        
        return container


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

    def __getitem__(self, index):
        # decode frames to video_list
        if self.modality in ['RGB', 'video']:
            if self.modality == 'video':
                _num_retries = 10
                for i_try in range(_num_retries):
                    record = copy.deepcopy(self.video_list[index])
                    directory = os.path.join(self.root_path, record.path)
                    video_list = self._decord_decode(directory)
                    # video_list = self._decord_pyav(directory)
                    if video_list is None:
                        print("Failed to decode video idx {} from {}; trial {}".format(
                            index, directory, i_try)
                        )
                        index = random.randint(0, len(self.video_list))
                        continue
                    break
            else :
                record = self.video_list[index]
                video_list = os.listdir(os.path.join(self.root_path, record.path))

            if not self.test_mode: # train/val
                segment_indices = self._sample_indices(video_list) if self.random_shift else self._get_val_indices(video_list) 
            else: # test
                segment_indices = self._get_test_indices(video_list)

            return self.get(record, video_list, segment_indices)
        elif self.modality in ['iframe', 'mv', 'residual']:
            if self.modality == 'mv':
                representation_idx = 1
            elif self.modality == 'residual':
                representation_idx = 2
            else:
                representation_idx = 0


            if not self.test_mode:
                video_record = random.choice(self.video_list)  # 从 self._video_list 中随机选择一个视频路径、标签和帧数。
                video_path = os.path.join(self.root_path, video_record.path)
                label = video_record.label
                num_frames = video_record.num_frames
            else:
                video_path = os.path.join(self.root_path, self.video_list[index].path)
                label = self.video_list[index].label
                num_frames = self.video_list[index].num_frames

            frames = []
            for seg in range(self.num_segments):   # 获取num segment

                if not self.test_mode:
                    gop_index, gop_pos = self._get_train_frame_index(num_frames, seg)
                else:
                    gop_index, gop_pos = self._get_test_frame_index(num_frames, seg)
                # print(f"video_path: {video_path}, modality: {self.modality}, num_frames:{num_frames},gop_index: {gop_index}, gop_pos: {gop_pos}, representation_idx: {representation_idx}, self.accumulate: {self.accumulate}")
                with coviar_lock:  # 串行化CoViAR调用
                    img = load(video_path, gop_index, gop_pos,
                            representation_idx, self.accumulate)
                
                if img is None:
                    print('Error: loading video %s failed.' % video_path)
                    img = np.zeros((256, 256, 2)) if self.modality == 'mv' else np.zeros((256, 256, 3))
                else:
                    if self.modality == 'mv':
                        img = clip_and_scale(img, 20)
                        img += 128
                        img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)
                    elif self.modality == 'residual':
                        img += 128
                        img = (np.minimum(np.maximum(img, 0), 255)).astype(np.uint8)

                if self.modality == 'iframe':
                    img = color_aug(img)

                    # BGR to RGB. (PyTorch uses RGB according to doc.)
                    img = img[..., ::-1]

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


    def _load_image(self, directory, idx):
        if self.modality == 'RGB':
            try:
                return [Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format(idx))).convert('RGB')]
                
            except Exception:
                print('error loading image:', os.path.join(self.root_path, directory, self.image_tmpl.format(idx)))
                return [Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format(1))).convert('RGB')]


    def get(self, record, video_list, indices):
        images = list()
        for seg_ind in indices:
            p = int(seg_ind)
            if self.modality == 'video':
                seg_imgs = [Image.fromarray(video_list[p - 1].asnumpy()).convert('RGB')]
            else:
                seg_imgs = self._load_image(record.path, p)
            images.extend(seg_imgs)
            if p < len(video_list):
                p += 1
        if self.num_sample > 1:
            frame_list = []
            label_list = []
            for _ in range(self.num_sample):
                process_data, record_label = self.transform((images, record.label))
                frame_list.append(process_data)
                label_list.append(record_label)
            return frame_list, label_list
        else:
            process_data, record_label = self.transform((images, record.label))
            return process_data, record_label

    def __len__(self):
        return len(self.video_list)

  
if __name__ == '__main__':
    import sys
    import traceback
    from torchvision import transforms
    
    print("=== CoViAR 数据加载测试 ===")
    
    # 简单的变换
    transform_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    # 测试不同的modality
    modalities = ['iframe', 'mv', 'residual']
    
    for modality in modalities:
        print(f"\n--- 测试 {modality} 模式 ---")
        
        try:
            # 创建数据集（使用你的路径）
            train_data = Video_dataset(
                root_path='/mnt/data/hmdb51/mpeg4_videos',  # 使用你的路径
                list_file='lists/hmdb51/train_rgb_split_1.txt',
                labels_file='lists/hmdb51/hmdb51_labels.csv', 
                num_segments=4,  # 减少segment数量以便测试
                modality=modality, 
                transform=None,  # 先不用变换
                random_shift=True,
                test_mode=False
            )
            
            print(f"数据集大小: {len(train_data)}")
            
            if len(train_data) == 0:
                print("❌ 数据集为空!")
                continue
            
            # 创建数据加载器（减少batch_size和worker数量）
            data_loader = torch.utils.data.DataLoader(
                train_data, 
                batch_size=2,  # 减少batch size
                shuffle=True,
                num_workers=0,  # 单线程避免多线程问题
                pin_memory=False
            )
            
            success_count = 0
            error_count = 0
            max_test_batches = 5  # 只测试5个batch
            
            print(f"开始测试 {modality} 模式...")
            
            for i, (inputs, labels) in enumerate(data_loader):
                try:
                    print(f"Batch {i}: shape={inputs.shape}, labels={labels.tolist()}")
                    success_count += 1
                    
                    if i >= max_test_batches - 1:
                        break
                        
                except Exception as e:
                    error_count += 1
                    print(f"❌ Batch {i} 失败: {e}")
                    traceback.print_exc()
                    
                    if error_count >= 3:  # 连续3次失败就停止
                        print("连续失败太多，停止测试")
                        break
            
            print(f"✅ {modality} 测试完成: 成功 {success_count}, 失败 {error_count}")
            
        except Exception as e:
            print(f"❌ {modality} 模式初始化失败: {e}")
            traceback.print_exc()
    
    print("\n=== 单个视频详细测试 ===")
    
    # 测试单个已知正常的视频
    test_video = '/mnt/data/hmdb51/mpeg4_videos/talk/Fellowship_6_talk_h_cm_np1_fr_goo_13.mp4'
    
    if os.path.exists(test_video):
        print(f"测试视频: {test_video}")
        
        try:
            # 获取视频信息
            import coviar
            num_gops = coviar.get_num_gops(test_video)
            num_frames = coviar.get_num_frames(test_video)
            print(f"GOP数: {num_gops}, 帧数: {num_frames}")
            
            # 测试不同的加载参数
            test_cases = [
                (0, 0, 0, True),   # I-frame
                (0, 1, 1, True),   # MV
                (0, 1, 2, True),   # Residual
                (1, 0, 0, True),   # 另一个GOP的I-frame
                (1, 2, 1, True),   # 另一个GOP的MV
            ]
            
            for gop_idx, gop_pos, repr_idx, accumulate in test_cases:
                if gop_idx < num_gops:
                    try:
                        result = coviar.load(test_video, gop_idx, gop_pos, repr_idx, accumulate)
                        if result is not None:
                            print(f"✅ GOP{gop_idx}_pos{gop_pos}_repr{repr_idx}: {result.shape}")
                        else:
                            print(f"❌ GOP{gop_idx}_pos{gop_pos}_repr{repr_idx}: None")
                    except Exception as e:
                        print(f"❌ GOP{gop_idx}_pos{gop_pos}_repr{repr_idx}: {e}")
                        
        except Exception as e:
            print(f"视频信息获取失败: {e}")
    else:
        print(f"测试视频不存在: {test_video}")
    
    print("\n=== 资源清理测试 ===")
    
    # 测试是否是资源泄漏问题
    try:
        test_video = '/mnt/data/hmdb51/mpeg4_videos/brush_hair/brush_my_hair_without_wearing_the_glasses_brush_hair_u_nm_np1_fr_goo_0.mp4'
        
        print("连续加载同一视频100次...")
        success_count = 0
        
        for i in range(100):
            try:
                result = coviar.load(test_video, 0, 0, 0, True)
                if result is not None:
                    success_count += 1
                if i % 20 == 0:
                    print(f"进度: {i}/100, 成功: {success_count}")
            except Exception as e:
                print(f"第{i}次加载失败: {e}")
                break
                
        print(f"连续加载完成: {success_count}/100 成功")
        
    except Exception as e:
        print(f"资源清理测试失败: {e}")
    
    print("\n=== 内存使用情况 ===")
    try:
        import psutil
        import gc
        
        process = psutil.Process()
        memory_info = process.memory_info()
        print(f"当前内存使用: {memory_info.rss / 1024 / 1024:.2f} MB")
        
        # 强制垃圾回收
        gc.collect()
        
        memory_info_after = process.memory_info()
        print(f"垃圾回收后内存: {memory_info_after.rss / 1024 / 1024:.2f} MB")
        
    except ImportError:
        print("psutil 未安装，无法检查内存使用")
    except Exception as e:
        print(f"内存检查失败: {e}")
    
    print("\n=== 测试完成 ===")
