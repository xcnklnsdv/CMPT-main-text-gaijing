import torch
import numpy as np

# 加载数据
video_sims = torch.load('video_sentence_fusion/k400_video_sims.pt')
video_labels = torch.load('video_sentence_fusion/k400_video_labels.pt')

print("=== 详细分析 ===")

# 如果是相似度矩阵（通常是2D）
if len(video_sims.shape) == 2:
    print(f"相似度矩阵形状: {video_sims.shape[0]} 个视频 × {video_sims.shape[1]} 个句子/类别")
    
    # 查看每个视频的最高相似度对应的索引
    top1_indices = torch.argmax(video_sims, dim=1)
    print(f"前10个视频的最高相似度对应索引: {top1_indices[:10]}")
    
    # 查看预测准确率
    correct = (top1_indices == video_labels).sum().item()
    total = len(video_labels)
    accuracy = correct / total * 100
    print(f"Top-1 准确率: {accuracy:.2f}% ({correct}/{total})")

# 标签分布
unique_labels, counts = torch.unique(video_labels, return_counts=True)
print(f"\n标签分布:")
print(f"总共 {len(unique_labels)} 个不同的类别")
print(f"标签范围: {unique_labels.min().item()} - {unique_labels.max().item()}")

# 查看具体的标签分布（如果类别不太多）
if len(unique_labels) <= 20:
    for label, count in zip(unique_labels, counts):
        print(f"  类别 {label.item()}: {count.item()} 个样本")

print("=== 更详细的性能分析 ===")

# Top-5 准确率
_, top5_indices = torch.topk(video_sims, 5, dim=1)
correct_top5 = 0
for i in range(len(video_labels)):
    if video_labels[i] in top5_indices[i]:
        correct_top5 += 1

top5_accuracy = correct_top5 / len(video_labels) * 100
print(f"Top-5 准确率: {top5_accuracy:.2f}% ({correct_top5}/{len(video_labels)})")

# 每个类别的样本数量分布
unique_labels, counts = torch.unique(video_labels, return_counts=True)
print(f"\n=== 类别分布统计 ===")
print(f"平均每类样本数: {counts.float().mean():.1f}")
print(f"最多样本的类别: {counts.max().item()} 个样本")
print(f"最少样本的类别: {counts.min().item()} 个样本")

# 查看置信度分布
max_sims = torch.max(video_sims, dim=1)[0]
print(f"\n=== 置信度分析 ===")
print(f"最高相似度分数范围: [{max_sims.min():.4f}, {max_sims.max():.4f}]")
print(f"平均最高相似度: {max_sims.mean():.4f}")

# 错误分析：看看哪些类别容易被误分类
top1_indices = torch.argmax(video_sims, dim=1)
wrong_predictions = video_labels != top1_indices
print(f"\n=== 错误分析 ===")
print(f"错误预测数量: {wrong_predictions.sum().item()}")

# 显示一些错误案例
wrong_indices = torch.where(wrong_predictions)[0][:10]
print("前10个错误预测案例:")
for idx in wrong_indices:
    true_label = video_labels[idx].item()
    pred_label = top1_indices[idx].item()
    confidence = video_sims[idx, pred_label].item()
    print(f"  视频{idx}: 真实类别={true_label}, 预测类别={pred_label}, 置信度={confidence:.4f}")
