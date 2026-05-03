import re

k400_file = 'k400_val.txt'
se320_file = 'kinetics_rgb_val_se320.txt'
output_file = 'merged_val.txt'
unmatched_file = 'unmatched_val.txt'

# 第一步：读取 se320，构建 video_id -> value 映射字典
se320_dict = {}  # WuhLZtI61KA -> value
video_ids = []   # 方便 fallback 的前缀匹配
with open(se320_file, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            path = parts[0]  # e.g., washing_hair/WuhLZtI61KA
            value = parts[1]
            video_id = path.split('/')[-1]
            se320_dict[video_id] = value
            video_ids.append(video_id)

# 第二步：读取 k400，尝试精确匹配，找不到时 fallback 前缀匹配
matched = 0
fallback_matched = 0
unmatched = 0

with open(k400_file, 'r') as fin, \
     open(output_file, 'w') as fout, \
     open(unmatched_file, 'w') as funmatch:

    for line in fin:
        parts = line.strip().split()
        if len(parts) == 3:
            video_path, _, label = parts
            filename = video_path.split('/')[-1].replace('.mp4', '')

            # Step 1: 精确匹配
            if filename in se320_dict:
                fout.write(f"{video_path} {se320_dict[filename]} {label}\n")
                matched += 1
                continue

            # Step 2: fallback 只要视频ID是filename的前缀
            matched_flag = False
            for vid in video_ids:
                if filename.startswith(vid):
                    fout.write(f"{video_path} {se320_dict[vid]} {label}\n")
                    fallback_matched += 1
                    matched_flag = True
                    break

            if not matched_flag:
                funmatch.write(line)
                unmatched += 1

# 输出统计信息
print(f"✅ 精确匹配成功：{matched}")
print(f"🔍 前缀匹配成功（fallback）：{fallback_matched}")
print(f"❌ 未匹配条目数：{unmatched}")
print(f"📄 输出文件：{output_file}")
print(f"📄 未匹配文件：{unmatched_file}")
