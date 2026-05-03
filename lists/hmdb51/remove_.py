#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON文件semantic_description字段下划线替换脚本
将JSON文件中所有semantic_description字段的下划线(_)替换为空格( )
"""

import json
import sys
import os

def modify_semantic_description(input_file, output_file=None):
    """
    修改JSON文件中semantic_description字段的下划线为空格
    
    Args:
        input_file (str): 输入JSON文件路径
        output_file (str): 输出JSON文件路径，如果为None则覆盖原文件
    """
    try:
        # 读取JSON文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 如果没有指定输出文件，则覆盖原文件
        if output_file is None:
            output_file = input_file
        
        # 统计修改信息
        total_entries = len(data)
        modified_count = 0
        
        print(f"开始处理 {total_entries} 个条目...")
        print("-" * 50)
        
        # 遍历所有条目并修改semantic_description
        for key, value in data.items():
            if isinstance(value, dict) and 'semantic_description' in value:
                original_desc = value['semantic_description']
                # 将下划线替换为空格
                modified_desc = original_desc.replace('_', ' ')
                
                # 如果有修改，则更新并记录
                if original_desc != modified_desc:
                    value['semantic_description'] = modified_desc
                    modified_count += 1
                    print(f"修改: '{original_desc}' -> '{modified_desc}'")
        
        # 保存修改后的数据
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print("-" * 50)
        print(f"处理完成!")
        print(f"总条目数: {total_entries}")
        print(f"修改条目数: {modified_count}")
        print(f"输出文件: {output_file}")
        
        return True
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        return False
    except json.JSONDecodeError:
        print(f"错误: {input_file} 不是有效的JSON文件")
        return False
    except Exception as e:
        print(f"错误: {str(e)}")
        return False

def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python script.py <输入文件> [输出文件]")
        print("  如果不指定输出文件，将覆盖原文件")
        print()
        print("示例:")
        print("  python script.py data.json")
        print("  python script.py data.json modified_data.json")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 文件 '{input_file}' 不存在")
        sys.exit(1)
    
    # 执行修改
    success = modify_semantic_description(input_file, output_file)
    
    if success:
        print("\\n脚本执行成功!")
    else:
        print("\\n脚本执行失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()