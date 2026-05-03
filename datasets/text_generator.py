import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

class EnhancedTextGenerator:
    """增强的文本生成器，基于动作类别生成丰富描述"""
    
    def __init__(self, labels_file):
        """初始化，读取标签文件"""
        self.action_mapping = self._load_action_mapping(labels_file)
        self.action_templates = self._initialize_action_templates()
        print(f"✅ 加载了 {len(self.action_mapping)} 个动作类别")
    
    def _load_action_mapping(self, labels_file):
        """从CSV文件读取动作标签映射"""
        try:
            df = pd.read_csv(labels_file)
            action_mapping = {}
            for _, row in df.iterrows():
                action_id = int(row['id'])
                action_name = str(row['name']).strip()
                action_mapping[action_id] = action_name
            return action_mapping
        except Exception as e:
            print(f"❌ 读取标签文件失败: {e}")
            # 返回默认映射
            return {i: f"action_{i}" for i in range(51)}
    
    def _initialize_action_templates(self):
        """初始化动作特异性模板"""
        return {
            "brush hair": {
                "motion_patterns": ["rhythmic vertical strokes", "repetitive grooming motion", "upward and downward brushing"],
                "characteristics": ["hand-to-hair coordination", "gentle rhythmic movement", "personal care activity"],
                "intensity_desc": {
                    "high": "vigorous brushing strokes",
                    "medium": "steady brushing motion", 
                    "low": "gentle hair grooming"
                }
            },
            "cartwheel": {
                "motion_patterns": ["rotational body movement", "acrobatic motion", "circular limb coordination"],
                "characteristics": ["full body rotation", "athletic coordination", "dynamic balance"],
                "intensity_desc": {
                    "high": "explosive cartwheel execution",
                    "medium": "controlled cartwheel motion",
                    "low": "slow cartwheel practice"
                }
            },
            "catch": {
                "motion_patterns": ["reactive hand movement", "object tracking", "interceptive action"],
                "characteristics": ["hand-eye coordination", "quick response", "anticipatory movement"],
                "intensity_desc": {
                    "high": "rapid catching motion",
                    "medium": "steady catching action",
                    "low": "gentle catch attempt"
                }
            },
            "chew": {
                "motion_patterns": ["rhythmic jaw movement", "mastication motion", "repetitive chewing"],
                "characteristics": ["facial muscle coordination", "eating behavior", "oral activity"],
                "intensity_desc": {
                    "high": "vigorous chewing",
                    "medium": "normal chewing motion",
                    "low": "gentle mastication"
                }
            },
            "clap": {
                "motion_patterns": ["rhythmic hand movement", "applause motion", "synchronized clapping"],
                "characteristics": ["hand-to-hand coordination", "celebratory gesture", "rhythmic timing"],
                "intensity_desc": {
                    "high": "enthusiastic clapping",
                    "medium": "steady applause",
                    "low": "gentle hand clapping"
                }
            },
            "climb": {
                "motion_patterns": ["upward body movement", "limb coordination", "progressive ascent"],
                "characteristics": ["strength-based activity", "vertical progression", "grip coordination"],
                "intensity_desc": {
                    "high": "rapid climbing motion",
                    "medium": "steady climbing pace",
                    "low": "careful climbing approach"
                }
            },
            "dribble": {
                "motion_patterns": ["ball bouncing motion", "repetitive dribbling", "hand-ball coordination"],
                "characteristics": ["sports activity", "rhythmic ball control", "athletic skill"],
                "intensity_desc": {
                    "high": "fast-paced dribbling",
                    "medium": "controlled ball dribbling",
                    "low": "slow practice dribbling"
                }
            },
            "eat": {
                "motion_patterns": ["hand-to-mouth movement", "feeding motion", "consumption activity"],
                "characteristics": ["eating behavior", "coordinated movement", "nutritional activity"],
                "intensity_desc": {
                    "high": "rapid eating motion",
                    "medium": "normal eating pace",
                    "low": "careful eating behavior"
                }
            },
            "fall floor": {
                "motion_patterns": ["downward body movement", "loss of balance", "gravity-induced motion"],
                "characteristics": ["uncontrolled descent", "impact motion", "balance failure"],
                "intensity_desc": {
                    "high": "sudden dramatic fall",
                    "medium": "controlled falling motion",
                    "low": "gentle descent to floor"
                }
            },
            "fencing": {
                "motion_patterns": ["sword thrusting motion", "defensive positioning", "combat choreography"],
                "characteristics": ["athletic precision", "weapon coordination", "strategic movement"],
                "intensity_desc": {
                    "high": "aggressive fencing attack",
                    "medium": "controlled fencing technique",
                    "low": "practice fencing motion"
                }
            }
        }
    
    def generate_semantic_description(self, compressed_features, action_label):
        """基于压缩域特征和动作类别生成语义描述"""
        
        # 获取动作名称
        action_name = self._get_action_name(action_label)
        
        # 分析各类特征
        iframe_analysis = self._analyze_iframe_features(compressed_features.get('iframe_features', []))
        mv_analysis = self._analyze_mv_features(compressed_features.get('mv_features', []))
        residual_analysis = self._analyze_residual_features(compressed_features.get('residual_features', []))
        
        # 生成动作特异性描述
        action_specific = self._generate_action_specific_description(
            action_name, mv_analysis, iframe_analysis
        )
        
        # 组合最终描述
        final_description = self._combine_descriptions(
            action_name, action_specific, iframe_analysis, mv_analysis, residual_analysis
        )
        
        return final_description
    
    def _get_action_name(self, action_label):
        """获取动作名称"""
        if isinstance(action_label, str) and action_label.startswith("action_"):
            try:
                label_id = int(action_label.split("_")[1])
                return self.action_mapping.get(label_id, action_label)
            except:
                return action_label
        elif isinstance(action_label, int):
            return self.action_mapping.get(action_label, f"action_{action_label}")
        else:
            return str(action_label)
    
    def _analyze_iframe_features(self, iframe_features):
        """分析I-frame特征"""
        if not iframe_features:
            return {"scene_complexity": "unknown", "lighting": "unknown", "clarity": "unknown"}
        
        # 过滤有效特征
        valid_features = [f for f in iframe_features if f is not None]
        if not valid_features:
            return {"scene_complexity": "unknown", "lighting": "unknown", "clarity": "unknown"}
        
        # 计算平均特征
        avg_features = {}
        for key in valid_features[0].keys():
            values = [f[key] for f in valid_features if key in f and f[key] is not None]
            if values:
                avg_features[key] = np.mean(values)
        
        analysis = {}
        
        # 场景复杂度
        texture_complexity = avg_features.get('texture_complexity', 0)
        if texture_complexity > 30:
            analysis['scene_complexity'] = "complex textured environment"
        elif texture_complexity > 15:
            analysis['scene_complexity'] = "moderately detailed scene"
        else:
            analysis['scene_complexity'] = "simple background"
        
        # 光照条件
        brightness = avg_features.get('brightness_mean', 128)
        if brightness > 180:
            analysis['lighting'] = "bright lighting conditions"
        elif brightness < 80:
            analysis['lighting'] = "dim lighting environment"
        else:
            analysis['lighting'] = "normal lighting"
        
        # 图像清晰度
        edge_strength = avg_features.get('edge_strength', 0)
        if edge_strength > 0.1:
            analysis['clarity'] = "sharp image quality"
        else:
            analysis['clarity'] = "soft image quality"
        
        return analysis
    
    def _analyze_mv_features(self, mv_features):
        """分析MV特征"""
        if not mv_features:
            return {"intensity": "unknown", "direction": "unknown", "consistency": "unknown"}
        
        # 过滤有效特征
        valid_features = [f for f in mv_features if f is not None]
        if not valid_features:
            return {"intensity": "unknown", "direction": "unknown", "consistency": "unknown"}
        
        # 计算平均特征
        avg_features = {}
        for key in valid_features[0].keys():
            values = [f[key] for f in valid_features if key in f and f[key] is not None]
            if values:
                avg_features[key] = np.mean(values)
        
        analysis = {}
        
        # 运动强度
        motion_intensity = avg_features.get('motion_intensity_mean', 0)
        if motion_intensity > 3:
            analysis['intensity'] = "high"
        elif motion_intensity > 1:
            analysis['intensity'] = "medium"
        else:
            analysis['intensity'] = "low"
        
        # 运动方向
        h_dom = avg_features.get('horizontal_dominance', 0)
        v_dom = avg_features.get('vertical_dominance', 0)
        if h_dom > v_dom * 1.5:
            analysis['direction'] = "primarily horizontal movement"
        elif v_dom > h_dom * 1.5:
            analysis['direction'] = "primarily vertical movement"
        else:
            analysis['direction'] = "mixed directional movement"
        
        # 运动一致性
        consistency = avg_features.get('direction_consistency', 0)
        if consistency > 0.7:
            analysis['consistency'] = "highly coordinated"
        elif consistency > 0.4:
            analysis['consistency'] = "moderately coordinated"
        else:
            analysis['consistency'] = "scattered motion pattern"
        
        return analysis
    
    def _analyze_residual_features(self, residual_features):
        """分析残差特征"""
        if not residual_features:
            return {"predictability": "unknown"}
        
        # 过滤有效特征
        valid_features = [f for f in residual_features if f is not None]
        if not valid_features:
            return {"predictability": "unknown"}
        
        # 计算平均特征
        avg_features = {}
        for key in valid_features[0].keys():
            values = [f[key] for f in valid_features if key in f and f[key] is not None]
            if values:
                avg_features[key] = np.mean(values)
        
        analysis = {}
        
        # 运动可预测性
        prediction_accuracy = avg_features.get('prediction_accuracy', 0)
        if prediction_accuracy > 0.8:
            analysis['predictability'] = "smooth predictable motion"
        elif prediction_accuracy > 0.6:
            analysis['predictability'] = "moderately predictable motion"
        else:
            analysis['predictability'] = "complex unpredictable motion"
        
        return analysis
    
    def _generate_action_specific_description(self, action_name, mv_analysis, iframe_analysis):
        """生成动作特异性描述"""
        if action_name not in self.action_templates:
            return f"typical {action_name} characteristics"
        
        template = self.action_templates[action_name]
        intensity = mv_analysis.get('intensity', 'medium')
        
        # 选择动作特异性描述
        action_desc = template['intensity_desc'].get(intensity, f"typical {action_name} motion")
        
        # 添加运动模式描述
        if mv_analysis.get('direction') != 'unknown':
            if action_name == "brush hair" and "vertical" in mv_analysis.get('direction', ''):
                action_desc += " with characteristic vertical brushing strokes"
            elif action_name == "clap" and mv_analysis.get('consistency') == 'highly coordinated':
                action_desc += " with rhythmic hand coordination"
        
        return action_desc
    
    def _combine_descriptions(self, action_name, action_specific, iframe_analysis, mv_analysis, residual_analysis):
        """组合所有描述"""
        
        description_parts = []
        
        # 添加动作特异性描述
        description_parts.append(action_specific)
        
        # 添加场景描述
        if iframe_analysis.get('scene_complexity') != 'unknown':
            description_parts.append(iframe_analysis['scene_complexity'])
        
        # 添加图像质量描述
        if iframe_analysis.get('clarity') != 'unknown':
            description_parts.append(iframe_analysis['clarity'])
        
        # 添加运动描述
        if mv_analysis.get('direction') != 'unknown':
            description_parts.append(mv_analysis['direction'])
        
        if mv_analysis.get('consistency') != 'unknown':
            description_parts.append(mv_analysis['consistency'])
        
        # 添加光照描述
        if iframe_analysis.get('lighting') != 'unknown' and iframe_analysis['lighting'] != 'normal lighting':
            description_parts.append(iframe_analysis['lighting'])
        
        # 添加运动可预测性
        if residual_analysis.get('predictability') != 'unknown':
            description_parts.append(residual_analysis['predictability'])
        
        # 构建自然语言描述
        if len(description_parts) <= 1:
            return f"A {action_name} action featuring {description_parts[0] if description_parts else 'basic motion characteristics'}"
        elif len(description_parts) == 2:
            return f"A {action_name} action featuring {description_parts[0]} and {description_parts[1]}"
        else:
            return f"A {action_name} action featuring {', '.join(description_parts[:-1])}, and {description_parts[-1]}"
