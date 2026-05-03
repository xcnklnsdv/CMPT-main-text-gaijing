# volume_transforms.py
import torch
import numpy as np
from datasets.transforms import ToTorchFormatTensor

def ClipToTensor():
    """替代 volume_transforms.ClipToTensor"""
    class ClipToTensorWrapper:
        def __call__(self, clip):
            if isinstance(clip, list):
                # 如果是图像列表
                if hasattr(clip[0], 'mode'):  # PIL 图像
                    # 转换为 numpy 数组
                    clip_array = np.stack([np.array(img) for img in clip], axis=0)
                    # 转换为 tensor: (T, H, W, C) -> (C, T, H, W)
                    tensor = torch.from_numpy(clip_array).permute(3, 0, 1, 2).float()
                    return tensor / 255.0
                else:  # numpy 数组列表
                    clip_array = np.stack(clip, axis=0)
                    tensor = torch.from_numpy(clip_array).permute(3, 0, 1, 2).float()
                    return tensor / 255.0
            elif isinstance(clip, np.ndarray):
                # 如果已经是 numpy 数组
                if len(clip.shape) == 4:  # (T, H, W, C)
                    tensor = torch.from_numpy(clip).permute(3, 0, 1, 2).float()
                else:  # (H, W, C*T)
                    # 需要重新整形
                    H, W, CT = clip.shape
                    T = CT // 3  # 假设是 RGB
                    clip = clip.reshape(H, W, T, 3).transpose(2, 0, 1, 3)  # (T, H, W, C)
                    tensor = torch.from_numpy(clip).permute(3, 0, 1, 2).float()
                return tensor / 255.0
            else:
                raise ValueError(f"Unsupported clip type: {type(clip)}")
    
    return ClipToTensorWrapper()
