import torch
import torch.utils.data as data
import decord
import os
import torchvision
import numpy as np
from numpy.random import randint
import io
import pandas as pd
import random
import einops
from PIL import Image
import torchvision.transforms as transforms
import math
import copy

from Coviar.transforms import GroupMultiScaleCrop,GroupRandomHorizontalFlip,color_aug

from coviar import load

#全局变量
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

#对输入的图像进行缩放和截断操作，从而得到一个范围恰当的图像，以便后续处理
def clip_and_scale(img, size):
    #将图像元素值范围将被约束在 [-127,127]之间。arr.astype(np.int32) 将arr数组元素转化为32位整数类型
    return (img * (127.5 / size)).astype(np.int32)
def get_seg_range(n, num_segments, seg, representation):
        #如果representation是mv/residual n数量减一
        if representation in ['residual', 'mv']:
            n -= 1
        #片段大小：将总长度 n-1 分成 num_segments 份（排除第一帧）
        seg_size = float(n - 1) / num_segments
        #片段开始位置和片段结束位置  np.round(a,decimals=n) 将a四舍五入保留n位
        seg_begin = int(np.round(seg_size * seg))
        seg_end = int(np.round(seg_size * (seg+1)))
        #一个片段至少1帧
        if seg_end == seg_begin:
            seg_end = seg_begin + 1
        #如果representation是mv/residual，调整帧开始位置
        if representation in ['residual', 'mv']:
            # Exclude the 0-th frame, because it's an I-frmae.
            return seg_begin + 1, seg_end + 1

        return seg_begin, seg_end
#用于根据帧索引（frame_idx）和形式（representation）来计算 GOP（Group of Pictures） 的位置
#一个视频序列包括3个gop，（0，1，2）为gop_index；一个gop包含多个帧(GOP_SIZE)，gop_pos指帧索引
def get_gop_pos(frame_idx, representation):
    #//为整除运算，用帧索引整除GOP 的大小（GOP_SIZE：是指在该 GOP 中包含的帧数量）获得GOP索引
    gop_index = frame_idx // GOP_SIZE
    #用帧索引取余GOP大小获得gop_pos
    gop_pos = frame_idx % GOP_SIZE
    #如果representation是residual/mv，并且gop_pos是第一帧，将gop_index减一，gop_pos调为最后一帧
    if representation in ['residual', 'mv']:
        if gop_pos == 0:
            gop_index -= 1
            gop_pos = GOP_SIZE - 1
    #否则将gop_pos调为第一帧
    else:
        gop_pos = 0
    return gop_index, gop_pos
class Video_dataset(data.Dataset):
    def __init__(self, root_path, list_file, labels_file,
                 num_segments=1, modality='RGB', new_length=1,
                 image_tmpl='img_{:05d}.jpg', transform=None,
                 random_shift=True, test_mode=False,
                 index_bias=1, dense_sample=False, test_clips=3,
                 num_sample=1):
        self.iframe = True
        self.residual = True
        self.mv = True
        self._input_size =224
        self._input_mean = torch.from_numpy(
            np.array([0.485, 0.456, 0.406]).reshape((1, 3, 1, 1))).float()
        #self._input_std：输入图像的标准差。一个形状为(1, 3, 1, 1)的张量，存储了RGB三个通道的标准差
        self._input_std = torch.from_numpy(
            np.array([0.229, 0.224, 0.225]).reshape((1, 3, 1, 1))).float()
        self._accumulate = True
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
        # self._load_list(list_file)

    # def _load_list(self, video_list):
    #     #创建一个空列表 self._video_list，用于存储视频文件的信息
    #     self._video_list = []
    #     #打开 video_list 文本文件，并使用 with open(video_list, 'r') as f: 的上下文管理器来确保文件在使用完毕后自动关闭。
    #     with open(video_list, 'r') as f:
    #         for line in f:
    #             #对于每一行，使用 .strip() 方法去除首尾的空白字符，并使用 .split() 方法将行拆分成多个部分，按空格进行分割。
    #             #拆分成三个部分，视频，_，标签
    #             video, _, label = line.strip().split()
    #             #根据视频文件名构造视频文件的完整路径，通过 os.path.join(self._data_root, video[:-4] + '.mp4') 拼接文件路径。
    #             #[:-4] 是对字符串进行切片操作，截取除去最后四个字符（也就是文件扩展名）之外的部分。
    #             #这种方式可以确保在不同操作系统上使用正确的路径分隔符，并且能够根据输入的路径和文件名创建正确的文件路径，方便处理视频文件。
    #             # print('----------------------------------------------------------------')
    #             # print(self.root_path)
    #             # print(video)
    #             video_path = os.path.join(self.root_path, video + '.mp4')
    #             # print(video_path)
    #             # print('++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    #             # exit()
    #             #创建一个元组 (video_path, int(label), get_num_frames(video_path))，添加到列表中,表示一个视频信息
    #             #video_path 是视频文件的完整路径。  int(label) 是标签，转换为整数类型 
    #             #get_num_frames(video_path) 是调用了一个名为 get_num_frames() 的函数(coviar导入），用于获取视频文件的帧数。
    #             self._video_list.append((
    #                 video_path,
    #                 int(label),
    #                 get_num_frames(video_path)))
    #     #输出加载了多少视频信息
    #     print('%d videos loaded.' % len(self._video_list))

    @property
    def total_length(self):
        return self.num_segments * self.seg_length
    
    @property
    def classes(self):
        classes_all = pd.read_csv(self.labels_file)
        return classes_all.values.tolist()
    
    def _parse_list(self):
        if self.modality in ['RGB', 'video']:
            # check the frame number is large >3:  查看训练集和验证集视频数量并输出
            tmp = [x.strip().split(' ') for x in open(self.list_file)]
            if len(tmp[0]) == 3: # skip remove_missin for decording "raw_video label" type dataset_config
                if not self.test_mode:
                    tmp = [item for item in tmp if int(item[1]) >= 8]
            self.video_list = [VideoRecord(item) for item in tmp]
            print('video number:%d' % (len(self.video_list)))
        elif self.modality in ['compress_mpeg']:
            # check the frame number is large >3:  查看训练集和验证集视频数量并输出
            tmp = [x.strip().split(' ') for x in open(self.list_file)]
            if len(tmp[0]) == 3:  # skip remove_missin for decording "raw_video label" type dataset_config
                if self.test_mode == False:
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

    def __getitem__(self, index):
        # decode frames to video_list
        if self.modality == 'video':
            _num_retries = 1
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
            if not self.test_mode: # train/val
            # print(video_list)
            # print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
                segment_indices = self._sample_indices(video_list) if self.random_shift else self._get_val_indices(video_list) 
            else: # test
                segment_indices = self._get_test_indices(video_list)
        elif self.modality == 'RGB':
            record = self.video_list[index]
            video_list = os.listdir(os.path.join(self.root_path, record.path))
            if not self.test_mode: # train/val
            # print(video_list)
            # print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
                segment_indices = self._sample_indices(video_list) if self.random_shift else self._get_val_indices(video_list) 
            else: # test
                segment_indices = self._get_test_indices(video_list)
        else:
            record = self.video_list[index]
            video_list =None
            segment_indices = index

        
        # out , lable= self.get(record, video_list, segment_indices)
        # print(f'list_id{record.label}')
        
        return self.get(record, video_list, segment_indices)


    def _load_image(self, directory, idx):
        if self.modality == 'RGB':
            try:
                return [Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format(idx))).convert('RGB')]
            except Exception:
                print('error loading image:', os.path.join(self.root_path, directory, self.image_tmpl.format(idx)))
                return [Image.open(os.path.join(self.root_path, directory, self.image_tmpl.format(1))).convert('RGB')]
    # def _get_video(self, video_path,  sample="rand"):
    #         # video_mask = torch.ones((max_frames,), dtype=torch.int)
    #         # assert hevc_config is not None, "hevc_config should be set when using read_frames_compressed_domain"
    #         video, _ = read_frames_compressed_domain(video_path,
    #                                 resample_num_gop=16, resample_num_mv=59,
    #                                 resample_num_res=59,
    #                                 with_residual=True,
    #                                 pre_extract=False,
    #                                 sample=sample)
    #         return video
   
    def _get_train_frame_index(self, num_frames, seg, representation):
        # Compute the range of the segment.
       
        seg_begin, seg_end = get_seg_range(num_frames, self.num_segments, seg,
                                                 representation=representation)
       

        # Sample one frame from the segment.在这个片段内随机抽取一个帧的索引（使用 random.randint() 函数），这个帧就是要获取的训练帧。
        v_frame_idx = random.randint(seg_begin, seg_end - 1)
        #返回该帧所在gop的gop_index和所在gop的gop_pos
        return get_gop_pos(v_frame_idx, representation)
    
    def _get_test_frame_index(self, num_frames, seg,representation):
        if representation in ['mv', 'residual']:
            num_frames -= 1

        seg_size = float(num_frames - 1) / self.num_segments
        #计算抽取测试的帧
        v_frame_idx = int(np.round(seg_size * (seg + 0.5)))
        #如果表示方式是 'mv' 或 'residual'，则需要额外处理。将 v_frame_idx 加1，以确保选择的测试帧不是最后一个帧。
        if representation in ['mv', 'residual']:
            v_frame_idx += 1

        return get_gop_pos(v_frame_idx, representation)
    
    def get(self, record, video_list, indices):
        if self.modality == 'RGB' or self.modality == 'video':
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
        elif self.modality == 'compress_mpeg':
                #根据_representation类型给representation_idx赋值
            
            mv_representation_idx = 1
        
            res_representation_idx = 2
        
            iframe_representation_idx = 0

            #判断是否在训练模式，如果是，随机抽取加载视频信息（视频路径，标签，帧数），否则在测试集中按照索引选取对应的视频样本
            if self.test_mode == False:
                videorecord = random.choice(self.video_list)
                video_path = os.path.join(self.root_path, videorecord.path)
                label = videorecord.label
                num_frames = videorecord.num_frames
                
            else:
                videorecord = self.video_list[indices]
                video_path = os.path.join(self.root_path, videorecord.path)
                label = videorecord.label
                num_frames = videorecord.num_frames
            #用于存储视频帧。
            iframe = []
            residual = []
            mv = []
            #遍历片段数
            for seg in range(self.num_segments):
                #如果在训练，从片段中抽取一个gop中的1帧（gop_index,gop_pos)，否则测试抽取1帧
                if self.test_mode == False:
                    if self.iframe:
                        representation = 'iframe'
                        gop_index_iframe, gop_pos_iframe = self._get_train_frame_index(num_frames, seg,representation)
                    if self.residual:
                        representation = 'residual'
                        gop_index_residual, gop_pos_residual = self._get_train_frame_index(num_frames, seg,representation)
                    if self.mv:
                        representation = 'mv'
                        gop_index_mv, gop_pos_mv = self._get_train_frame_index(num_frames, seg,representation)
                    
                else:
                    if self.iframe:
                        representation = 'iframe'
                        gop_index_iframe, gop_pos_iframe = self._get_test_frame_index(num_frames, seg,representation)
                    if self.residual:
                        representation = 'residual'
                        gop_index_residual, gop_pos_residual = self._get_test_frame_index(num_frames, seg,representation)
                    if self.mv:
                        representation = 'mv'
                        gop_index_mv, gop_pos_mv = self._get_test_frame_index(num_frames, seg,representation)
                if self.iframe:#加载图片
                   
                    iframe_img = load(video_path, gop_index_iframe, gop_pos_iframe,
                            iframe_representation_idx, self._accumulate)
                    # print(iframe_img)
                    # exit()
                if self.residual:
                    res_img = load(video_path, gop_index_residual, gop_pos_residual,
                        res_representation_idx, self._accumulate)
                if self.mv:
                    mv_img = load(video_path, gop_index_mv, gop_pos_mv,
                        mv_representation_idx, self._accumulate)

                if iframe_img is None:
                    print('Error: loading video %s failed.' % video_path)
                    exit()
                    # iframe_img = np.zeros((256, 256, 2)) if self._representation == 'mv' else np.zeros((256, 256, 3))
                else:
                    if self.mv:
                        mv_img = clip_and_scale(mv_img, 20)
                        mv_img += 128
                        mv_img = (np.minimum(np.maximum(mv_img, 0), 255)).astype(np.uint8)
                    if self.residual:
                        res_img += 128
                        res_img = (np.minimum(np.maximum(res_img, 0), 255)).astype(np.uint8)

                if self.iframe:
                    iframe_img = color_aug(iframe_img)

                    # BGR to RGB. (PyTorch uses RGB according to doc.)
                    iframe_img = iframe_img[..., ::-1]

                iframe.append(iframe_img)
                residual.append(res_img)
                mv.append(mv_img)

            if self.iframe:
                # scales = [1, .875, .75, .66]
                # transform =torchvision.transforms.Compose(
                #     [GroupMultiScaleCrop(self._input_size, scales),
                #     GroupRandomHorizontalFlip(is_mv=False)])
                iframe = self.transform(iframe)
                iframe = np.array(iframe)
                iframe = np.transpose(iframe, (0, 3, 1, 2))
                iframe = torch.from_numpy(iframe).float() / 255.0
                iframe = (iframe - self._input_mean) / self._input_std

            if self.residual:
                # scales = [1, .875, .75]
                # transform =torchvision.transforms.Compose(
                #     [GroupMultiScaleCrop(self._input_size, scales),
                #     GroupRandomHorizontalFlip(is_mv=False)])
                residual = self.transform(residual)
                residual = np.array(residual)
                residual = np.transpose(residual, (0, 3, 1, 2))
                residual = torch.from_numpy(residual).float() / 255.0
                residual = (residual - 0.5) / self._input_std

            if self.mv:
                # scales = [1, .875, .75]
                # transform =torchvision.transforms.Compose(
                #     [GroupMultiScaleCrop(self._input_size, scales),
                #     GroupRandomHorizontalFlip(is_mv=True)])
                mv = self.transform(mv)
                mv = np.array(mv)
                mv = np.transpose(mv, (0, 3, 1, 2))
                mv = torch.from_numpy(mv).float() / 255.0
                mv = (mv - 0.5)
            # print('=========================================================')
            
            return iframe,residual,mv,label
        else:
            video_path = os.path.join(self.root_path, f"{record.path}.mp4")
            seg_imgs = self._get_video(video_path)
            # print(type(seg_imgs))
            iframe = seg_imgs['iframe']
            residual = seg_imgs['residual']
            # mv = seg_imgs['residual']
            to_pil = transforms.ToPILImage()
            iframe = [to_pil(iframe[i]) for i in range(iframe.shape[0])]
            # print(residual.shape)
            residual = einops.rearrange(residual, "n_gop n_bp c h w->(n_gop n_bp) c h w")
            # print(type(residual))
            # print(residual.shape)
            residual = [to_pil(residual[i]) for i in range(residual.shape[0])]
            # output_dir = "test_output/data/dataset/images"
            # os.makedirs(output_dir, exist_ok=True)
            # print(len(images))
            # for i in range(len(images)):
            #     images[i].save(os.path.join(output_dir, f"iframe_{i:05d}.jpg"))
            # exit()
            process_data1, record_label = self.transform((iframe, record.label))
            process_data2, _ = self.transform((residual, record.label))
            
            return process_data1,process_data2, record_label
    
    def __len__(self):
        return len(self.video_list)
    
def main():
    train_loader = torch.utils.data.DataLoader(
        Video_dataset(
            '/home/mm/td/BIKE/datasets/Chmdb51',
           'lists/hmdb51/train_rgb_split_1.txt',
           'lists/hmdb51/hmdb51_labels.csv',
            num_segments=0,
            modality='compress_mpeg',
            transform=None,
           
            ),
        batch_size=1, shuffle=True,
        num_workers=1, pin_memory=True)
  
    for i, inputs in enumerate(train_loader):
        pass

if __name__ == '__main__':
    main()