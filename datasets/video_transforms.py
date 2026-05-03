# video_transforms.py
import torchvision
import os
import sys
# from Coviar.transforms import color_aug
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取上一级目录
parent_dir = os.path.dirname(current_dir)
# 将上一级目录添加到系统路径
sys.path.append(parent_dir)

# 现在尝试导入+
try:
    from Coviar.transforms import color_aug
    from coviar import get_num_frames, load
except ImportError:
    print("找不到 Coviar 模块，请检查目录结构")
    print(f"当前添加到路径的目录: {parent_dir}")
    print(f"系统路径包含: {sys.path}")
    
    # 尝试查找 Coviar 模块的位置
    for root, dirs, files in os.walk(parent_dir):
        if "Coviar" in dirs:
            coviar_path = os.path.join(root, "Coviar")
            print(f"找到可能的 Coviar 路径: {coviar_path}")
            sys.path.append(root)
            try:
                from Coviar.transforms import GroupScale, GroupCenterCrop, GroupMultiScaleCrop, GroupRandomHorizontalFlip
                from coviar import get_num_frames, load
                print("成功导入 Coviar 模块")
                break
            except ImportError:
                print(f"从 {coviar_path} 导入失败")



from datasets.transforms import GroupRandomSizedCrop as GroupRandomResizedCrop
import torch
import numpy as np
import torch
import random
import numpy as np
from PIL import Image, ImageOps
import torchvision.transforms as transforms

class GroupRandomHorizontalFlip(object):
    """随机水平翻转一组图像"""
    def __init__(self, is_flow=False):
        self.is_flow = is_flow

    def __call__(self, img_group):
        if random.random() < 0.5:
            ret = [img.transpose(Image.FLIP_LEFT_RIGHT) for img in img_group]
            if self.is_flow:
                for i in range(0, len(ret), 2):
                    # 对于光流数据，需要翻转 x 分量
                    ret[i] = ImageOps.invert(ret[i])
            return ret
        else:
            return img_group

class GroupScale(object):
    """缩放一组图像"""
    def __init__(self, size, interpolation=Image.BILINEAR):
        self.worker = transforms.Resize(size, interpolation)

    def __call__(self, img_group):
        return [self.worker(img) for img in img_group]

class GroupCenterCrop(object):
    """中心裁剪一组图像"""
    def __init__(self, size):
        self.worker = transforms.CenterCrop(size)

    def __call__(self, img_group):
        return [self.worker(img) for img in img_group]

class GroupRandomCrop(object):
    """随机裁剪一组图像"""
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, img_group):
        w, h = img_group[0].size
        th, tw = self.size

        out_images = []
        x1 = random.randint(0, w - tw) if w > tw else 0
        y1 = random.randint(0, h - th) if h > th else 0

        for img in img_group:
            if w == tw and h == th:
                out_images.append(img)
            else:
                out_images.append(img.crop((x1, y1, x1 + tw, y1 + th)))

        return out_images

class GroupMultiScaleCrop(object):
    """多尺度裁剪一组图像"""
    def __init__(self, input_size, scales=None, max_distort=1, fix_crop=True, more_fix_crop=True):
        self.scales = scales if scales is not None else [1, .875, .75, .66]
        self.max_distort = max_distort
        self.fix_crop = fix_crop
        self.more_fix_crop = more_fix_crop
        self.input_size = input_size if not isinstance(input_size, int) else [input_size, input_size]
        self.interpolation = Image.BILINEAR

    def __call__(self, img_group):
        im_size = img_group[0].size

        crop_w, crop_h, offset_w, offset_h = self._sample_crop_size(im_size)
        crop_img_group = [img.crop((offset_w, offset_h, offset_w + crop_w, offset_h + crop_h)) for img in img_group]
        ret_img_group = [img.resize(self.input_size, self.interpolation) for img in crop_img_group]
        return ret_img_group

    def _sample_crop_size(self, im_size):
        image_w, image_h = im_size[0], im_size[1]

        # find a crop size
        base_size = min(image_w, image_h)
        crop_sizes = [int(base_size * x) for x in self.scales]
        crop_h = [self.input_size[1] if abs(x - self.input_size[1]) < 3 else x for x in crop_sizes]
        crop_w = [self.input_size[0] if abs(x - self.input_size[0]) < 3 else x for x in crop_sizes]

        pairs = []
        for i, h in enumerate(crop_h):
            for j, w in enumerate(crop_w):
                if abs(i - j) <= self.max_distort:
                    pairs.append((w, h))

        crop_pair = random.choice(pairs)
        if not self.fix_crop:
            w_offset = random.randint(0, image_w - crop_pair[0])
            h_offset = random.randint(0, image_h - crop_pair[1])
        else:
            w_offset, h_offset = self._sample_fix_offset(image_w, image_h, crop_pair[0], crop_pair[1])

        return crop_pair[0], crop_pair[1], w_offset, h_offset

    def _sample_fix_offset(self, image_w, image_h, crop_w, crop_h):
        offsets = self.fill_fix_offset(self.more_fix_crop, image_w, image_h, crop_w, crop_h)
        return random.choice(offsets)

    @staticmethod
    def fill_fix_offset(more_fix_crop, image_w, image_h, crop_w, crop_h):
        w_step = (image_w - crop_w) // 4
        h_step = (image_h - crop_h) // 4

        ret = list()
        ret.append((0, 0))  # upper left
        ret.append((4 * w_step, 0))  # upper right
        ret.append((0, 4 * h_step))  # lower left
        ret.append((4 * w_step, 4 * h_step))  # lower right
        ret.append((2 * w_step, 2 * h_step))  # center

        if more_fix_crop:
            ret.append((0, 2 * h_step))  # center left
            ret.append((4 * w_step, 2 * h_step))  # center right
            ret.append((2 * w_step, 4 * h_step))  # lower center
            ret.append((2 * w_step, 0 * h_step))  # upper center

            ret.append((1 * w_step, 1 * h_step))  # upper left quarter
            ret.append((3 * w_step, 1 * h_step))  # upper right quarter
            ret.append((1 * w_step, 3 * h_step))  # lower left quarter
            ret.append((3 * w_step, 3 * h_step))  # lower righ quarter

        return ret

def Compose(transforms):
    """替代 video_transforms.Compose"""
    return torchvision.transforms.Compose(transforms)

def Resize(size, interpolation='bilinear'):
    """替代 video_transforms.Resize"""
    # 需要适配接口，因为你的 GroupScale 处理的是 numpy 数组
    class ResizeWrapper:
        def __init__(self, size):
            self.size = size
            
        def __call__(self, frames):
            # 假设输入是 numpy 数组列表
            resizer = GroupScale(self.size)
            return resizer(frames)
    
    return ResizeWrapper(size)

def CenterCrop(size):
    """替代 video_transforms.CenterCrop"""
    class CenterCropWrapper:
        def __init__(self, size):
            self.size = size
            
        def __call__(self, frames):
            cropper = GroupCenterCrop(self.size)
            return cropper(frames)
    
    return CenterCropWrapper(size)

def Normalize(mean, std):
    """替代 video_transforms.Normalize"""
    class NormalizeWrapper:
        def __init__(self, mean, std):
            self.mean = mean
            self.std = std
            
        def __call__(self, tensor):
            # 简单的标准化实现
            if isinstance(tensor, torch.Tensor):
                for i, (m, s) in enumerate(zip(self.mean, self.std)):
                    tensor[i] = (tensor[i] - m) / s
            return tensor
    
    return NormalizeWrapper(mean, std)

def create_random_augment(input_size, auto_augment=None, interpolation='bilinear'):
    """替代 video_transforms.create_random_augment"""
    return Compose([
        GroupMultiScaleCrop(input_size[0]),
        GroupRandomHorizontalFlip(),
    ])


def random_resized_crop(images, target_height, target_width, scale=(0.08, 1.0), ratio=(3./4., 4./3.)):
    """替代 video_transforms.random_resized_crop"""
    # 使用 datasets/transforms.py 中的 GroupRandomSizedCrop
    from datasets.transforms import GroupRandomSizedCrop
    cropper = GroupRandomSizedCrop(target_height)
    return cropper((images, 0))[0]  # 返回处理后的图像，忽略标签

def horizontal_flip(prob, images):
    """替代 video_transforms.horizontal_flip"""
    import random
    if random.random() < prob:
        flipper = GroupRandomHorizontalFlip()
        return flipper(images)
    return images
import random
import math
from PIL import Image, ImageOps
import numpy as np
class GroupMultiScaleCrop(object):
    def __init__(self, input_size, scales=None, max_distort=1, fix_crop=True, more_fix_crop=True):
        self.scales = scales if scales is not None else [1, .875, .75, .66]
        self.max_distort = max_distort
        self.fix_crop = fix_crop
        self.more_fix_crop = more_fix_crop
        self.input_size = input_size if not isinstance(input_size, int) else [input_size, input_size]
        self.interpolation = Image.BILINEAR

    def __call__(self, img_group):
        im_size = img_group[0].size

        crop_w, crop_h, offset_w, offset_h = self._sample_crop_size(im_size)
        crop_img_group = [img.crop((offset_w, offset_h, offset_w + crop_w, offset_h + crop_h)) for img in img_group]
        ret_img_group = [img.resize((self.input_size[0], self.input_size[1]), self.interpolation)
                         for img in crop_img_group]
        return ret_img_group

    def _sample_crop_size(self, im_size):
        image_w, image_h = im_size[0], im_size[1]

        # find a crop size
        base_size = min(image_w, image_h)
        crop_sizes = [int(base_size * x) for x in self.scales]
        crop_h = [self.input_size[1] if abs(x - self.input_size[1]) < 3 else x for x in crop_sizes]
        crop_w = [self.input_size[0] if abs(x - self.input_size[0]) < 3 else x for x in crop_sizes]

        pairs = []
        for i, h in enumerate(crop_h):
            for j, w in enumerate(crop_w):
                if abs(i - j) <= self.max_distort:
                    pairs.append((w, h))

        crop_pair = random.choice(pairs)
        if not self.fix_crop:
            w_offset = random.randint(0, image_w - crop_pair[0])
            h_offset = random.randint(0, image_h - crop_pair[1])
        else:
            w_offset, h_offset = self._sample_fix_offset(image_w, image_h, crop_pair[0], crop_pair[1])

        return crop_pair[0], crop_pair[1], w_offset, h_offset

    def _sample_fix_offset(self, image_w, image_h, crop_w, crop_h):
        offsets = self.fill_fix_offset(self.more_fix_crop, image_w, image_h, crop_w, crop_h)
        return random.choice(offsets)

    @staticmethod
    def fill_fix_offset(more_fix_crop, image_w, image_h, crop_w, crop_h):
        w_step = (image_w - crop_w) // 4
        h_step = (image_h - crop_h) // 4

        ret = list()
        ret.append((0, 0))  # upper left
        ret.append((4 * w_step, 0))  # upper right
        ret.append((0, 4 * h_step))  # lower left
        ret.append((4 * w_step, 4 * h_step))  # lower right
        ret.append((2 * w_step, 2 * h_step))  # center

        if more_fix_crop:
            ret.append((0, 2 * h_step))  # center left
            ret.append((4 * w_step, 2 * h_step))  # center right
            ret.append((2 * w_step, 4 * h_step))  # lower center
            ret.append((2 * w_step, 0 * h_step))  # upper center

            ret.append((1 * w_step, 1 * h_step))  # upper left quarter
            ret.append((3 * w_step, 1 * h_step))  # upper right quarter
            ret.append((1 * w_step, 3 * h_step))  # lower left quarter
            ret.append((3 * w_step, 3 * h_step))  # lower righ quarter

        return ret