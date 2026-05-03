# random_erasing.py
import torch
import random
import math

class RandomErasing:
    def __init__(self, probability=0.5, mode='pixel', max_count=1, num_splits=0, device='cpu'):
        self.probability = probability
        self.mode = mode
        self.max_count = max_count
        self.num_splits = num_splits
        self.device = device
        
    def __call__(self, tensor):
        if random.random() > self.probability:
            return tensor
            
        if isinstance(tensor, torch.Tensor):
            return self._erase_tensor(tensor)
        else:
            return tensor
    
    def _erase_tensor(self, tensor):
        # tensor shape: (C, T, H, W) or (C, H, W)
        if len(tensor.shape) == 4:
            C, T, H, W = tensor.shape
        else:
            C, H, W = tensor.shape
            T = 1
            tensor = tensor.unsqueeze(1)
            
        # 随机擦除区域
        for _ in range(self.max_count):
            area = H * W
            target_area = random.uniform(0.02, 0.4) * area
            aspect_ratio = random.uniform(0.3, 3.3)
            
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            
            if w < W and h < H:
                x1 = random.randint(0, W - w)
                y1 = random.randint(0, H - h)
                
                if self.mode == 'pixel':
                    # 用随机值填充
                    tensor[:, :, y1:y1+h, x1:x1+w] = torch.randn_like(tensor[:, :, y1:y1+h, x1:x1+w])
                else:
                    # 用 0 填充
                    tensor[:, :, y1:y1+h, x1:x1+w] = 0
        
        if len(tensor.shape) == 4 and T == 1:
            tensor = tensor.squeeze(1)
            
        return tensor
