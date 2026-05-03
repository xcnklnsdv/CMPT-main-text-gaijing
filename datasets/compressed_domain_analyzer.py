import torch
import numpy as np
from scipy import stats
import cv2

class CompressedDomainAnalyzer:
    """压缩域特征分析器"""
    
    def __init__(self):
        self.gop_size = 12  # 使用你代码中的GOP_SIZE
        
    def analyze_iframe_features(self, iframe_data):
        """分析I-frame特征"""
        # 确保输入是正确的格式
        if iframe_data is None:
            return None
            
        # 处理不同的输入格式
        if len(iframe_data.shape) == 3:
            # RGB图像，转换为灰度
            if iframe_data.shape[2] == 3:
                gray = cv2.cvtColor(iframe_data, cv2.COLOR_RGB2GRAY)
            else:
                gray = iframe_data[:, :, 0]
        else:
            gray = iframe_data
        
        # 确保数据类型正确
        gray = gray.astype(np.uint8)
        
        try:
            # DCT变换模拟（简化版）
            h, w = gray.shape
            dct_blocks = []
            
            # 8x8块DCT变换
            for i in range(0, h-7, 8):
                for j in range(0, w-7, 8):
                    block = gray[i:i+8, j:j+8].astype(np.float32)
                    dct_block = cv2.dct(block)
                    dct_blocks.append(dct_block)
            
            if len(dct_blocks) == 0:
                return self._get_default_iframe_features()
                
            dct_blocks = np.array(dct_blocks)
            
            # 计算特征
            features = {
                'dc_energy': float(np.mean(dct_blocks[:, 0, 0])),
                'ac_energy': float(np.mean(np.abs(dct_blocks[:, 1:, 1:]))),
                'texture_complexity': float(self._calculate_texture_complexity(gray)),
                'edge_strength': float(self._calculate_edge_strength(gray)),
                'brightness_mean': float(np.mean(gray)),
                'brightness_std': float(np.std(gray)),
                'contrast': float(np.std(gray) / (np.mean(gray) + 1e-8))
            }
            
            return features
            
        except Exception as e:
            print(f"I-frame分析出错: {e}")
            return self._get_default_iframe_features()
    
    def analyze_mv_features(self, mv_data):
        """分析Motion Vector特征"""
        if mv_data is None:
            return None
            
        try:
            # 处理MV数据格式
            if len(mv_data.shape) == 3 and mv_data.shape[2] == 2:
                mv_x = mv_data[:, :, 0]
                mv_y = mv_data[:, :, 1]
            elif len(mv_data.shape) == 3 and mv_data.shape[2] == 3:
                # 如果是3通道，取前两个通道
                mv_x = mv_data[:, :, 0]
                mv_y = mv_data[:, :, 1]
            else:
                # 假设是单通道，分离x和y（这里需要根据你的实际数据格式调整）
                h, w = mv_data.shape
                mv_x = mv_data[:, :w//2] if w > h else mv_data
                mv_y = np.zeros_like(mv_x)
            
            # 计算运动特征
            mv_magnitude = np.sqrt(mv_x**2 + mv_y**2)
            mv_angle = np.arctan2(mv_y, mv_x)
            
            features = {
                'motion_intensity_mean': float(np.mean(mv_magnitude)),
                'motion_intensity_std': float(np.std(mv_magnitude)),
                'motion_density': float(np.sum(mv_magnitude > 1.0) / mv_magnitude.size),
                'static_ratio': float(np.sum(mv_magnitude < 0.5) / mv_magnitude.size),
                'direction_consistency': float(self._calculate_direction_consistency(mv_angle, mv_magnitude)),
                'horizontal_dominance': float(np.mean(np.abs(mv_x)) / (np.mean(mv_magnitude) + 1e-8)),
                'vertical_dominance': float(np.mean(np.abs(mv_y)) / (np.mean(mv_magnitude) + 1e-8))
            }
            
            return features
            
        except Exception as e:
            print(f"MV分析出错: {e}")
            return self._get_default_mv_features()
    
    def analyze_residual_features(self, residual_data):
        """分析Residual特征"""
        if residual_data is None:
            return None
            
        try:
            # 处理残差数据
            if len(residual_data.shape) == 3:
                residual_gray = np.mean(residual_data, axis=2)
            else:
                residual_gray = residual_data
            
            features = {
                'residual_magnitude_mean': float(np.mean(np.abs(residual_gray))),
                'residual_magnitude_std': float(np.std(np.abs(residual_gray))),
                'prediction_accuracy': float(1.0 - (np.mean(np.abs(residual_gray)) / 128.0)),
                'residual_sparsity': float(np.sum(np.abs(residual_gray) < 5) / residual_gray.size),
                'residual_outlier_ratio': float(np.sum(np.abs(residual_gray) > 50) / residual_gray.size)
            }
            
            return features
            
        except Exception as e:
            print(f"Residual分析出错: {e}")
            return self._get_default_residual_features()
    
    def _calculate_texture_complexity(self, image):
        """计算纹理复杂度"""
        try:
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            return np.mean(gradient_magnitude)
        except:
            return 0.0
    
    def _calculate_edge_strength(self, image):
        """计算边缘强度"""
        try:
            edges = cv2.Canny(image, 50, 150)
            return np.sum(edges > 0) / edges.size
        except:
            return 0.0
    
    def _calculate_direction_consistency(self, angles, magnitudes):
        """计算方向一致性"""
        try:
            significant_motion = magnitudes > np.mean(magnitudes)
            if np.sum(significant_motion) == 0:
                return 0.0
            
            significant_angles = angles[significant_motion]
            mean_angle = np.arctan2(np.mean(np.sin(significant_angles)), 
                                   np.mean(np.cos(significant_angles)))
            angular_variance = 1 - np.sqrt(np.mean(np.cos(significant_angles - mean_angle))**2 + 
                                          np.mean(np.sin(significant_angles - mean_angle))**2)
            return max(0.0, 1 - angular_variance)
        except:
            return 0.0
    
    def _get_default_iframe_features(self):
        """默认I-frame特征"""
        return {
            'dc_energy': 0.0,
            'ac_energy': 0.0,
            'texture_complexity': 0.0,
            'edge_strength': 0.0,
            'brightness_mean': 128.0,
            'brightness_std': 0.0,
            'contrast': 0.0
        }
    
    def _get_default_mv_features(self):
        """默认MV特征"""
        return {
            'motion_intensity_mean': 0.0,
            'motion_intensity_std': 0.0,
            'motion_density': 0.0,
            'static_ratio': 1.0,
            'direction_consistency': 0.0,
            'horizontal_dominance': 0.0,
            'vertical_dominance': 0.0
        }
    
    def _get_default_residual_features(self):
        """默认Residual特征"""
        return {
            'residual_magnitude_mean': 0.0,
            'residual_magnitude_std': 0.0,
            'prediction_accuracy': 1.0,
            'residual_sparsity': 1.0,
            'residual_outlier_ratio': 0.0
        }
