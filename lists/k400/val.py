import re

k400_file = 'k400_val.txt'
se320_file = 'kinetics_rgb_val_se320.txt'
output_file = 'merged_val.txt'
unmatched_file = 'unmatched_val.txt'

# 提取视频ID的函数（如 WuhLZtI61KA）
def extract_video_id_from_path(path):
    match = re.search(r'([a-zA-Z0-9_-]{11})', path)
    return match.group(1) if match else None

# 读取 se320 文件，构建 ID -> 数值 的映射
se320_dict = {}
with open(se320_file, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            vid = parts[0].strip()
            value = parts[1].strip()
            se320_dict[vid] = value

# 匹配并写入
matched = 0
unmatched = 0

with open(k400_file, 'r') as fin, \
     open(output_file, 'w') as fout, \
     open(unmatched_file, 'w') as funmatch:
    
    for line in fin:
        parts = line.strip().split()
        if len(parts) == 3:
            video_path, _, label = parts
            vid = extract_video_id_from_path(video_path)
            if vid and vid in se320_dict:
                new_value = se320_dict[vid]
                fout.write(f"{video_path} {new_value} {label}\n")
                matched += 1
            else:
                funmatch.write(line)
                unmatched += 1

# 打印统计信息
print(f"✅ 匹配成功条目数：{matched}")
print(f"❌ 未匹配条目数：{unmatched}")
print(f"📄 输出文件：{output_file}")
print(f"📄 未匹配文件：{unmatched_file}")
