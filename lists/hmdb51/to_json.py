#!/usr/bin/env python3
"""
JSON格式转换脚本
将caption_greedy_pred_test.json的数据转换为hmdb51_val_descriptions.json的格式

使用方法:
python convert_json.py hmdb51_val_descriptions.json caption_greedy_pred_test.json output.json
"""

import json
import sys
import os

def convert_json_format(hmdb51_file, caption_file, output_file):
    """
    将caption_greedy_pred_test.json格式转换为hmdb51_val_descriptions.json格式
    
    Args:
        hmdb51_file: 目标格式文件路径 (hmdb51_val_descriptions.json)
        caption_file: 源数据文件路径 (caption_greedy_pred_test.json)
        output_file: 输出文件路径
    """
    
    # 检查输入文件是否存在
    if not os.path.exists(hmdb51_file):
        raise FileNotFoundError(f"文件不存在: {hmdb51_file}")
    if not os.path.exists(caption_file):
        raise FileNotFoundError(f"文件不存在: {caption_file}")
    
    # 读取两个JSON文件
    print(f"读取目标格式文件: {hmdb51_file}")
    with open(hmdb51_file, 'r', encoding='utf-8') as f:
        hmdb51_data = json.load(f)
    
    print(f"读取源数据文件: {caption_file}")
    with open(caption_file, 'r', encoding='utf-8') as f:
        caption_data = json.load(f)
    
    # 创建一个从文件名到sentence的映射字典
    # 处理caption_data中的路径前缀问题
    filename_to_sentence = {}
    
    for full_path, content_list in caption_data["results"].items():
        # 提取文件名（去掉路径前缀，如 "brush_hair/filename" -> "filename"）
        filename = full_path.split('/')[-1]  # 取最后一部分作为文件名
        
        # 获取sentence（假设每个条目只有一个sentence）
        if content_list and len(content_list) > 0:
            sentence = content_list[0]["gt_sentence"]
            filename_to_sentence[filename] = sentence
    
    print(f"从caption文件中提取到 {len(filename_to_sentence)} 个文件名映射")
    
    # 复制hmdb51_data并替换semantic_description
    result_data = {}
    matched_count = 0
    unmatched_files = []
    
    for filename, content in hmdb51_data.items():
        # 复制原始内容
        new_content = content.copy()
        
        # 查找对应的sentence
        if filename in filename_to_sentence:
            new_content["semantic_description"] = filename_to_sentence[filename]
            matched_count += 1
        else:
            # 如果没找到匹配，保留原始描述
            unmatched_files.append(filename)
        
        result_data[filename] = new_content
    
    # 保存结果
    print(f"保存结果到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)
    
    # 输出统计信息
    print(f"\\n=== 转换完成 ===")
    print(f"总文件数: {len(hmdb51_data)}")
    print(f"成功匹配: {matched_count}")
    print(f"未匹配: {len(unmatched_files)}")
    print(f"匹配率: {matched_count/len(hmdb51_data)*100:.1f}%")
    
    if unmatched_files:
        print(f"\\n未匹配的文件 (前10个):")
        for file in unmatched_files[:10]:
            print(f"  {file}")
        if len(unmatched_files) > 10:
            print(f"  ... 还有 {len(unmatched_files) - 10} 个")
    
    return result_data

def main():
    if len(sys.argv) != 4:
        print("使用方法:")
        print("python convert_json.py <hmdb51_file> <caption_file> <output_file>")
        print("\\n参数说明:")
        print("  hmdb51_file:  目标格式文件 (hmdb51_val_descriptions.json)")
        print("  caption_file: 源数据文件 (caption_greedy_pred_test.json)")
        print("  output_file:  输出文件路径")
        sys.exit(1)
    
    hmdb51_file = sys.argv[1]
    caption_file = sys.argv[2]
    output_file = sys.argv[3]
    
    try:
        convert_json_format(hmdb51_file, caption_file, output_file)
        print(f"\\n✅ 转换成功! 结果已保存到: {output_file}")
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()