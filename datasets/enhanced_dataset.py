import sys
import os
import random
import copy
import numpy as np

# 导入你的原始数据集代码
from video import Video_dataset, VideoRecord, load, get_num_frames
from compressed_domain_analyzer import CompressedDomainAnalyzer

class Enhanced_Video_dataset(Video_dataset):
    """扩展的视频数据集，支持压缩域特征分析"""
    
    def __init__(self, *args, **kwargs):
        # 提取我们的参数
        self.enable_feature_analysis = kwargs.pop('enable_feature_analysis', False)
        self.max_analysis_segments = kwargs.pop('max_analysis_segments', 3)  # 限制分析的段数
        
        # 调用父类初始化
        super().__init__(*args, **kwargs)
        
        # 初始化分析器
        if self.enable_feature_analysis:
            self.analyzer = CompressedDomainAnalyzer()
            print("已启用压缩域特征分析")
    
    def extract_compressed_features_simple(self, video_path, num_frames, target_label):
        """简化的压缩域特征提取"""
        
        all_features = {
            'iframe_features': [],
            'mv_features': [],
            'residual_features': []
        }
        
        try:
            # 限制分析的GOP数量，避免处理时间过长
            max_gops = min(3, num_frames // 12)  # 最多分析3个GOP
            
            for gop_idx in range(max_gops):
                # 提取I-frame特征
                try:
                    iframe = load(video_path, gop_idx, 0, 0, self.accumulate)
                    if iframe is not None:
                        iframe_features = self.analyzer.analyze_iframe_features(iframe)
                        if iframe_features:
                            all_features['iframe_features'].append(iframe_features)
                except Exception as e:
                    print(f"I-frame提取失败 GOP {gop_idx}: {e}")
                    continue
                
                # 提取几个P-frame的特征
                max_p_frames = min(3, 12)  # 每个GOP最多分析3个P帧
                for p_pos in range(1, max_p_frames + 1):
                    try:
                        # Motion Vector
                        mv = load(video_path, gop_idx, p_pos, 1, self.accumulate)
                        if mv is not None:
                            mv_features = self.analyzer.analyze_mv_features(mv)
                            if mv_features:
                                all_features['mv_features'].append(mv_features)
                        
                        # Residual
                        residual = load(video_path, gop_idx, p_pos, 2, self.accumulate)
                        if residual is not None:
                            residual_features = self.analyzer.analyze_residual_features(residual)
                            if residual_features:
                                all_features['residual_features'].append(residual_features)
                                
                    except Exception as e:
                        print(f"P-frame提取失败 GOP {gop_idx} P {p_pos}: {e}")
                        continue
                        
        except Exception as e:
            print(f"特征提取总体失败 {video_path}: {e}")
        
        return all_features
    
    def get_sample_for_analysis(self, index):
        """获取用于分析的样本"""
        
        if self.modality not in ['iframe', 'mv', 'residual']:
            return None
        
        try:
            # 获取视频信息
            if not self.test_mode:
                video_record = random.choice(self.video_list)
            else:
                video_record = self.video_list[index]
            
            video_path = os.path.join(self.root_path, video_record.path)
            label = video_record.label
            num_frames = video_record.num_frames
            
            # 提取压缩域特征
            compressed_features = self.extract_compressed_features_simple(
                video_path, num_frames, label
            )
            
            return {
                'video_path': video_path,
                'label': label,
                'num_frames': num_frames,
                'compressed_features': compressed_features
            }
            
        except Exception as e:
            print(f"获取分析样本失败 index {index}: {e}")
            return None
