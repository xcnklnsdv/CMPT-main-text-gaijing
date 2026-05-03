import os
import lmdb
import msgpack
import numpy as np
from PIL import Image
from io import BytesIO
import cv2
import argparse
from tqdm import tqdm
import json
import pickle

def nparr_from_raw_rgb(raw):
    """从原始RGB数据创建numpy数组"""
    return np.array(Image.open(BytesIO(raw)).convert('RGB'))

def pil_from_raw_rgb(raw):
    """从原始RGB数据创建PIL图像"""
    return Image.open(BytesIO(raw)).convert('RGB')

class MultiLMDBExtractor:
    def __init__(self, lmdb_base_path, output_dir, save_format='raw'):
        """
        初始化多LMDB提取器
        
        Args:
            lmdb_base_path: LMDB基础路径（不包含具体文件名）
            output_dir: 输出目录
            save_format: 保存格式 ('raw', 'jpg', 'png', 'npy')
        """
        self.lmdb_base_path = lmdb_base_path
        self.output_dir = output_dir
        self.save_format = save_format.lower()
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 定义三个LMDB文件的信息
        self.lmdb_configs = {
            'frames': {
                'filename': 'kinetics400_train_compressed_frames.lmdb',
                'prefix': 'iframe',
                'env': None,
                'metadata': {}
            },
            'mvs': {
                'filename': 'kinetics400_train_compressed_mvs.lmdb', 
                'prefix': 'mv',
                'env': None,
                'metadata': {}
            },
            'residuals': {
                'filename': 'kinetics400_train_compressed_residuals.lmdb',
                'prefix': 'residual', 
                'env': None,
                'metadata': {}
            }
        }
        
        self._init_all_lmdb()
    
    def _init_all_lmdb(self):
        """初始化所有LMDB连接"""
        print("=== 初始化LMDB连接 ===")
        
        for db_type, config in self.lmdb_configs.items():
            lmdb_path = os.path.join(self.lmdb_base_path, config['filename'])
            
            if not os.path.exists(lmdb_path):
                print(f"警告: {db_type} LMDB文件不存在: {lmdb_path}")
                continue
                
            try:
                config['env'] = lmdb.open(
                    lmdb_path,
                    subdir=os.path.isdir(lmdb_path),
                    readonly=True,
                    lock=False,
                    readahead=True,
                    meminit=False,
                    max_readers=1
                )
                
                # 读取元数据
                with config['env'].begin(write=False) as txn:
                    config['metadata'] = {
                        'db_length': msgpack.loads(txn.get(b'__len__')),
                        'db_keys': msgpack.loads(txn.get(b'__keys__')),
                        'db_order': msgpack.loads(txn.get(b'__order__')),
                        'vlen_list': msgpack.loads(txn.get(b'__vlen__'))
                    }
                
                print(f"{db_type.upper()} LMDB:")
                print(f"  - 文件: {config['filename']}")
                print(f"  - 视频数量: {len(config['metadata']['db_order'])}")
                print(f"  - 总帧数: {config['metadata']['db_length']}")
                
            except Exception as e:
                print(f"初始化 {db_type} LMDB失败: {e}")
                config['env'] = None
    
    def _parse_video_name(self, video_name):
        """解析视频名称，分离类别和视频ID"""
        # 视频名称格式通常是 "class_name/video_id" 
        if '/' in video_name:
            class_name, video_id = video_name.split('/', 1)
        else:
            # 如果没有'/'，尝试其他分隔符或使用默认处理
            parts = video_name.split('_', 1)  # 假设用_分隔
            if len(parts) >= 2:
                class_name = parts[0]
                video_id = '_'.join(parts[1:])
            else:
                class_name = 'unknown'
                video_id = video_name
        
        return class_name, video_id
    
    def analyze_data_format(self, sample_count=2):
        """分析所有LMDB中数据的格式"""
        print("\n=== 数据格式分析 ===")
        
        # 使用frames LMDB作为主要参考
        frames_config = self.lmdb_configs['frames']
        if frames_config['env'] is None:
            print("frames LMDB未初始化，无法分析")
            return
        
        db_order = frames_config['metadata']['db_order']
        
        with frames_config['env'].begin(write=False) as txn:
            for i, video_name in enumerate(db_order[:sample_count]):
                print(f"\n视频 {video_name} (索引 {i}):")
                
                class_name, video_id = self._parse_video_name(video_name)
                print(f"  - 类别: {class_name}")
                print(f"  - 视频ID: {video_id}")
                
                # 分析每个LMDB的数据
                for db_type, config in self.lmdb_configs.items():
                    if config['env'] is None:
                        continue
                        
                    try:
                        with config['env'].begin(write=False) as db_txn:
                            video_key = f"{i:09d}".encode('ascii')
                            raw_data = db_txn.get(video_key)
                            
                            if raw_data is None:
                                print(f"  - {db_type.upper()}: 数据为空")
                                continue
                            
                            video_data = msgpack.loads(raw_data, raw=True, strict_map_key=False)
                            print(f"  - {db_type.upper()}: {len(video_data)} 帧")
                            
                            if len(video_data) > 0 and db_type == 'frames':
                                # 只对frames进行详细分析
                                first_frame_raw = video_data[0]
                                print(f"    * 原始数据大小: {len(first_frame_raw)} bytes")
                                
                                try:
                                    img_pil = pil_from_raw_rgb(first_frame_raw)
                                    img_np = nparr_from_raw_rgb(first_frame_raw)
                                    print(f"    * 图像尺寸: {img_pil.size}")
                                    print(f"    * NumPy形状: {img_np.shape}")
                                    print(f"    * 像素值范围: [{img_np.min()}, {img_np.max()}]")
                                except Exception as decode_error:
                                    print(f"    * 解码错误: {decode_error}")
                    
                    except Exception as e:
                        print(f"  - {db_type.upper()}: 解析错误 {e}")
    
    def extract_all_data(self):
        """提取所有LMDB数据到本地"""
        print(f"\n=== 开始提取数据到 {self.output_dir} ===")
        
        # 使用frames LMDB作为主要参考（因为它包含图像数据）
        frames_config = self.lmdb_configs['frames']
        if frames_config['env'] is None:
            print("错误: frames LMDB未初始化")
            return
        
        db_order = frames_config['metadata']['db_order']
        
        # 保存索引信息
        self._save_index_files()
        
        # 为每个LMDB创建事务
        transactions = {}
        for db_type, config in self.lmdb_configs.items():
            if config['env'] is not None:
                transactions[db_type] = config['env'].begin(write=False)
        
        try:
            # 遍历所有视频
            for i, video_name in enumerate(tqdm(db_order, desc="提取视频")):
                class_name, video_id = self._parse_video_name(video_name)
                
                # 创建目录结构: output_dir/class_name/video_id/
                video_dir = os.path.join(self.output_dir, class_name, video_id)
                os.makedirs(video_dir, exist_ok=True)
                
                # 保存视频元信息
                video_info = {
                    'original_name': video_name,
                    'class_name': class_name,
                    'video_id': video_id,
                    'video_index': i
                }
                
                # 处理每个LMDB的数据
                for db_type, config in self.lmdb_configs.items():
                    if db_type not in transactions:
                        continue
                    
                    try:
                        video_key = f"{i:09d}".encode('ascii')
                        raw_data = transactions[db_type].get(video_key)
                        
                        if raw_data is None:
                            print(f"警告: 视频 {video_name} 在 {db_type} 中数据为空")
                            continue
                        
                        # 解析视频数据
                        video_data = msgpack.loads(raw_data, raw=True, strict_map_key=False)
                        video_info[f'{db_type}_frame_count'] = len(video_data)
                        
                        # 保存每一帧
                        prefix = config['prefix']
                        for frame_idx, frame_raw in enumerate(video_data):
                            self._save_frame(frame_raw, video_dir, frame_idx, prefix, db_type)
                    
                    except Exception as e:
                        print(f"处理视频 {video_name} 的 {db_type} 数据时出错: {e}")
                        continue
                
                # 保存视频信息文件
                with open(os.path.join(video_dir, 'video_info.json'), 'w') as f:
                    json.dump(video_info, f, indent=2, ensure_ascii=False)
        
        finally:
            # 关闭所有事务
            for txn in transactions.values():
                txn.abort()
    
    def _save_frame(self, frame_raw, video_dir, frame_idx, prefix, db_type):
        """保存单帧数据"""
        try:
            if self.save_format == 'raw':
                # 保存原始数据
                filename = f"{prefix}_{frame_idx:06d}.raw"
                filepath = os.path.join(video_dir, filename)
                with open(filepath, 'wb') as f:
                    f.write(frame_raw)
            
            elif db_type == 'frames':  # 只有frames可以转换为图像格式
                if self.save_format in ['jpg', 'jpeg']:
                    img = pil_from_raw_rgb(frame_raw)
                    filename = f"{prefix}_{frame_idx:06d}.jpg"
                    filepath = os.path.join(video_dir, filename)
                    img.save(filepath, 'JPEG', quality=100)
                    
                elif self.save_format == 'png':
                    img = pil_from_raw_rgb(frame_raw)
                    filename = f"{prefix}_{frame_idx:06d}.png"
                    filepath = os.path.join(video_dir, filename)
                    img.save(filepath, 'PNG', compress_level=0)
                    
                elif self.save_format == 'npy':
                    img_np = nparr_from_raw_rgb(frame_raw)
                    filename = f"{prefix}_{frame_idx:06d}.npy"
                    filepath = os.path.join(video_dir, filename)
                    np.save(filepath, img_np)
            
            else:
                # 对于mvs和residuals，只能保存为raw格式
                filename = f"{prefix}_{frame_idx:06d}.raw"
                filepath = os.path.join(video_dir, filename)
                with open(filepath, 'wb') as f:
                    f.write(frame_raw)
                    
        except Exception as e:
            print(f"保存 {prefix} 帧 {frame_idx} 时出错: {e}")
    
    def _save_index_files(self):
        """保存索引文件"""
        # 收集所有元数据
        all_metadata = {}
        for db_type, config in self.lmdb_configs.items():
            if config['env'] is not None:
                all_metadata[db_type] = config['metadata']
        
        all_metadata['save_format'] = self.save_format
        all_metadata['lmdb_configs'] = {
            db_type: {
                'filename': config['filename'],
                'prefix': config['prefix']
            }
            for db_type, config in self.lmdb_configs.items()
        }
        
        # 保存为pickle格式
        with open(os.path.join(self.output_dir, 'index.pkl'), 'wb') as f:
            pickle.dump(all_metadata, f)
        
        # 保存JSON版本（转换bytes）
        try:
            json_data = self._convert_bytes_to_serializable(all_metadata.copy())
            with open(os.path.join(self.output_dir, 'index.json'), 'w') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"保存JSON索引时出错: {e}")
    
    def _convert_bytes_to_serializable(self, obj):
        """递归转换bytes对象为可序列化的格式"""
        if isinstance(obj, bytes):
            return obj.decode('utf-8', errors='ignore')
        elif isinstance(obj, list):
            return [self._convert_bytes_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._convert_bytes_to_serializable(value) for key, value in obj.items()}
        else:
            return obj
    
    def extract_sample_data(self, num_videos=5, frames_per_video=10):
        """提取样本数据用于测试"""
        print(f"\n=== 提取样本数据 (前{num_videos}个视频，每个视频{frames_per_video}帧) ===")
        
        frames_config = self.lmdb_configs['frames']
        if frames_config['env'] is None:
            print("错误: frames LMDB未初始化")
            return
        
        db_order = frames_config['metadata']['db_order']
        sample_dir = os.path.join(self.output_dir, 'samples')
        
        # 为每个LMDB创建事务
        transactions = {}
        for db_type, config in self.lmdb_configs.items():
            if config['env'] is not None:
                transactions[db_type] = config['env'].begin(write=False)
        
        try:
            for i, video_name in enumerate(db_order[:num_videos]):
                class_name, video_id = self._parse_video_name(video_name)
                
                # 创建样本目录
                video_dir = os.path.join(sample_dir, class_name, video_id)
                os.makedirs(video_dir, exist_ok=True)
                
                video_info = {
                    'original_name': video_name,
                    'class_name': class_name,
                    'video_id': video_id,
                    'video_index': i
                }
                
                # 处理每个LMDB的数据
                for db_type, config in self.lmdb_configs.items():
                    if db_type not in transactions:
                        continue
                    
                    try:
                        video_key = f"{i:09d}".encode('ascii')
                        raw_data = transactions[db_type].get(video_key)
                        
                        if raw_data is None:
                            continue
                        
                        video_data = msgpack.loads(raw_data, raw=True, strict_map_key=False)
                        max_frames = min(frames_per_video, len(video_data))
                        video_info[f'{db_type}_extracted_frames'] = max_frames
                        
                        prefix = config['prefix']
                        for frame_idx in range(max_frames):
                            self._save_frame(video_data[frame_idx], video_dir, frame_idx, prefix, db_type)
                    
                    except Exception as e:
                        print(f"处理样本视频 {video_name} 的 {db_type} 数据时出错: {e}")
                
                # 保存视频信息
                with open(os.path.join(video_dir, 'video_info.json'), 'w') as f:
                    json.dump(video_info, f, indent=2, ensure_ascii=False)
                
                print(f"已提取样本视频: {class_name}/{video_id}")
        
        finally:
            for txn in transactions.values():
                txn.abort()
    
    def __del__(self):
        """清理资源"""
        for config in self.lmdb_configs.values():
            if config['env']:
                config['env'].close()

def main():
    parser = argparse.ArgumentParser(description='多LMDB视频数据提取工具')
    parser.add_argument('--lmdb_base_path', required=True, 
                        help='LMDB基础路径（包含三个LMDB文件的目录）')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--format', default='raw', choices=['jpg', 'png', 'npy', 'raw'],
                        help='保存格式 (默认: raw)')
    parser.add_argument('--mode', default='analyze', choices=['analyze', 'sample', 'full'],
                        help='运行模式: analyze(分析), sample(样本), full(完整提取)')
    parser.add_argument('--sample_videos', type=int, default=5, help='样本模式下的视频数量')
    parser.add_argument('--sample_frames', type=int, default=10, help='样本模式下每个视频的帧数')
    
    args = parser.parse_args()
    
    # 创建提取器
    extractor = MultiLMDBExtractor(args.lmdb_base_path, args.output_dir, args.format)
    
    if args.mode == 'analyze':
        # 分析数据格式
        extractor.analyze_data_format()
        
    elif args.mode == 'sample':
        # 提取样本数据
        extractor.analyze_data_format(sample_count=2)
        extractor.extract_sample_data(args.sample_videos, args.sample_frames)
        
    elif args.mode == 'full':
        # 完整提取
        extractor.analyze_data_format(sample_count=2)
        extractor.extract_all_data()
    
    print("\n提取完成!")

if __name__ == '__main__':
    main()
