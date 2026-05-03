import os
import json
import numpy as np
from tqdm import tqdm

# 导入我们的模块
from enhanced_dataset import Enhanced_Video_dataset
from text_generator import EnhancedTextGenerator

def generate_enhanced_descriptions(
    root_path,
    list_file, 
    labels_file,
    output_file,
    modality='mv',
    max_samples=100
):
    """生成增强的压缩域语义描述（参考格式）"""
    
    print(f"🚀 开始生成增强的压缩域语义描述...")
    print(f"📊 模态: {modality}")
    print(f"🔢 最大样本数: {max_samples}")
    print(f"📁 标签文件: {labels_file}")
    
    # 检查文件是否存在
    for file_path, name in [(root_path, "视频根目录"), (list_file, "列表文件"), (labels_file, "标签文件")]:
        if not os.path.exists(file_path):
            print(f"❌ {name} 不存在: {file_path}")
            return None
    
    try:
        # 创建增强的文本生成器
        print("📝 初始化增强文本生成器...")
        text_generator = EnhancedTextGenerator(labels_file)
        
        # 创建数据集
        print("📂 创建增强数据集...")
        dataset = Enhanced_Video_dataset(
            root_path=root_path,
            list_file=list_file,
            labels_file=labels_file,
            modality=modality,
            num_segments=1,
            test_mode=True,
            enable_feature_analysis=True
        )
        
        print(f"✅ 数据集创建成功，总共 {len(dataset)} 个样本")
        
        # 存储结果（使用参考格式）
        enhanced_descriptions = {}
        successful_count = 0
        failed_count = 0
        
        # 限制处理的样本数量
        total_samples = min(len(dataset), max_samples)
        print(f"📊 将处理 {total_samples} 个样本")
        
        # 处理样本
        for i in tqdm(range(total_samples), desc="生成增强描述"):
            try:
                # 获取分析样本
                sample = dataset.get_sample_for_analysis(i)
                
                if sample is None:
                    print(f"⚠️  样本 {i} 获取失败")
                    failed_count += 1
                    continue
                
                video_path = sample['video_path']
                label = sample['label']
                num_frames = sample['num_frames']
                compressed_features = sample['compressed_features']
                
                # 生成增强的语义描述
                semantic_description = text_generator.generate_semantic_description(
                    compressed_features, 
                    label  # 直接传入数字标签
                )
                
                # 获取动作名称
                action_name = text_generator._get_action_name(label)
                
                # 生成视频ID（从文件名中提取，去掉扩展名）
                video_filename = os.path.basename(video_path)
                video_id = os.path.splitext(video_filename)[0]  # 去掉.mp4扩展名
                
                # 按照参考格式存储结果
                enhanced_descriptions[video_id] = {
                    "video_label_id": label,
                    "video_num_frame": num_frames,
                    "semantic_description": semantic_description  # 替换 classname_topk
                }
                
                successful_count += 1
                
                # 每10个样本打印一次详细进度
                if (i + 1) % 10 == 0:
                    print(f"\n📈 进度 {i+1}/{total_samples}:")
                    print(f"   📹 视频ID: {video_id}")
                    print(f"   🏷️  动作: {action_name} (标签: {label})")
                    print(f"   🎞️  帧数: {num_frames}")
                    print(f"   📝 语义描述: {semantic_description}")
                
            except Exception as e:
                print(f"❌ 处理样本 {i} 时出错: {e}")
                failed_count += 1
                continue
        
        # 保存结果
        print(f"\n💾 保存增强描述结果到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(enhanced_descriptions, f, ensure_ascii=False, indent=2)
        
        # 统计信息
        print(f"\n🎉 === 增强描述生成完成 ===")
        print(f"✅ 成功处理: {successful_count}")
        print(f"❌ 失败处理: {failed_count}")
        if successful_count + failed_count > 0:
            success_rate = successful_count / (successful_count + failed_count) * 100
            print(f"📊 成功率: {success_rate:.1f}%")
        print(f"📁 结果文件: {output_file}")
        
        # 显示增强的示例结果（参考格式）
        print(f"\n📝 === 参考格式示例 ===")
        sample_count = 0
        for video_id, desc_data in enhanced_descriptions.items():
            if sample_count >= 5:  # 显示前5个示例
                break
            print(f'\n{sample_count + 1}. "{video_id}": {{')
            print(f'    "video_label_id": {desc_data["video_label_id"]},')
            print(f'    "video_num_frame": {desc_data["video_num_frame"]},')
            print(f'    "semantic_description": "{desc_data["semantic_description"]}"')
            print(f'  }}')
            sample_count += 1
        
        return enhanced_descriptions
        
    except Exception as e:
        print(f"❌ 主函数执行出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """主函数"""
    
    # 配置参数
    config = {
        'root_path': "/mnt/data/hmdb51/mpeg4_videos",  # 视频根目录
        'list_file': "/home/fuh/BIKE-main/lists/hmdb51/train_rgb_split_1.txt",   # 列表文件
        'labels_file': "/home/fuh/BIKE-main/lists/hmdb51/hmdb51_labels.csv", # 标签文件
        'output_file': "/home/fuh/BIKE-main/lists/hmdb51/hmdb51_train_descriptions.json",  # 输出文件
        'modality': 'mv',  # 模态选择
        'max_samples': float('inf')  # 测试用少量样本
    }
    
    print("🎬 压缩域语义描述生成器（参考格式）")
    print("=" * 60)
    
    try:
        # 生成增强描述
        results = generate_enhanced_descriptions(**config)
        
        if results is not None:
            print(f"\n🎯 === 生成统计 ===")
            total_videos = len(results)
            
            # 统计不同标签的数量
            label_counts = {}
            for video_data in results.values():
                label_id = video_data['video_label_id']
                label_counts[label_id] = label_counts.get(label_id, 0) + 1
            
            print(f"📊 总视频数: {total_videos}")
            print(f"🏷️  标签类别数: {len(label_counts)}")
            print(f"🔝 标签分布:")
            for label_id, count in sorted(label_counts.items()):
                print(f"   标签 {label_id}: {count} 个视频")
            
            print(f"\n✅ 参考格式描述生成成功完成！")
            print(f"📄 输出格式示例:")
            print(f'   "video_id": {{')
            print(f'     "video_label_id": 标签ID,')
            print(f'     "video_num_frame": 帧数,')
            print(f'     "semantic_description": "语义描述句子"')
            print(f'   }}')
        else:
            print(f"\n❌ 参考格式描述生成失败！")
        
    except Exception as e:
        print(f"❌ 程序执行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
