
import sys
sys.path.append('/home/fuh/pytorch-coviar/data_loader')

import numpy as np
import coviar

# 测试视频文件
video_path = '/mnt/data/hmdb51/mpeg4_videos/dive/GoalKeeper_Training_2_dive_f_cm_np1_ba_bad_2.mp4'

print(f"测试视频: {video_path}")
print("开始加载...")

try:
    # 尝试加载第一帧
    frame = coviar.load(video_path, 0, 0, True,0)  # gop_idx=0, frame_idx=0, representation=0 (I-frame)
    print(f"✅ 成功加载帧，形状: {frame.shape}")
    
    # 尝试加载运动向量
    mv = coviar.load(video_path, 0, 1, 1,1)  # gop_idx=0, frame_idx=1, representation=1 (MV)
    print(f"✅ 成功加载运动向量，形状: {mv.shape}")
    
except Exception as e:
    print(f"❌ 加载失败: {e}")
    import traceback
    traceback.print_exc()
