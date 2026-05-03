import torch
import numpy as np
import os

def save_sims_to_txt():
    """
    读取 k400_video_sims.pt 文件并将内容保存到txt文件中
    """
    # 加载张量文件
    try:
        sims = torch.load('video_sentence_fusion/k400_video_sims.pt')
        labels = torch.load('video_sentence_fusion/k400_video_labels.pt')
        
        # 将张量移到CPU（如果在GPU上）
        if sims.is_cuda:
            sims = sims.cpu()
        if labels.is_cuda:
            labels = labels.cpu()
            
        print(f"成功加载文件:")
        print(f"  sims shape: {sims.shape}")
        print(f"  labels shape: {labels.shape}")
        
        num_samples = sims.shape[0]
        num_classes = sims.shape[1]
        
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
        return
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return
    
    # 创建输出目录
    os.makedirs('video_sentence_fusion', exist_ok=True)
    
    # 1. 保存完整的相似度矩阵（原始数值）
    print("正在保存完整相似度矩阵...")
    with open('video_sentence_fusion/sentence_sims_full_matrix.txt', 'w') as f:
        f.write(f"# 相似度矩阵\n")
        f.write(f"# 形状: {sims.shape} (样本数 x 类别数)\n")
        f.write(f"# 每行代表一个样本对{num_classes}个类别的相似度分数\n")
        f.write("# " + "="*100 + "\n\n")
        
        for i in range(num_samples):
            # 将每个样本的相似度分数写入一行
            scores = sims[i].numpy()
            scores_str = ' '.join([f"{score:.6f}" for score in scores])
            f.write(f"样本{i:4d}: {scores_str}\n")
            
            # 每100个样本打印一次进度
            if (i + 1) % 100 == 0:
                print(f"  已处理 {i+1}/{num_samples} 个样本")
    
    # 2. 保存每个样本的Top-5预测结果（如果类别数>=5）
    top_k = min(5, num_classes)
    print(f"正在保存Top-{top_k}预测结果...")
    with open('video_sentence_fusion/sentence_sims_top_predictions.txt', 'w') as f:
        f.write(f"# Top-{top_k} 预测结果\n")
        f.write(f"# 格式: 样本索引 真实标签 | Top1类别:置信度 Top2类别:置信度 ... Top{top_k}类别:置信度\n")
        f.write("# " + "="*120 + "\n\n")
        
        for i in range(num_samples):
            sample_scores = sims[i]
            true_label = labels[i].item()
            
            # 获取Top-k预测
            topk_values, topk_indices = torch.topk(sample_scores, top_k)
            
            # 格式化输出
            predictions_str = []
            for j in range(top_k):
                class_id = topk_indices[j].item()
                confidence = topk_values[j].item()
                predictions_str.append(f"{class_id}:{confidence:.6f}")
            
            f.write(f"样本{i:4d} 真实标签{true_label:3d} | {' '.join(predictions_str)}\n")
    
    # 3. 保存统计信息
    print("正在保存统计信息...")
    with open('video_sentence_fusion/sentence_sims_statistics.txt', 'w') as f:
        f.write("# 相似度矩阵统计信息\n")
        f.write("# " + "="*80 + "\n\n")
        
        # 基本统计
        f.write(f"矩阵形状: {sims.shape}\n")
        f.write(f"样本总数: {num_samples}\n")
        f.write(f"类别总数: {num_classes}\n\n")
        
        # 数值统计
        sims_np = sims.numpy()
        f.write("数值统计:\n")
        f.write(f"  最小值: {sims_np.min():.6f}\n")
        f.write(f"  最大值: {sims_np.max():.6f}\n")
        f.write(f"  平均值: {sims_np.mean():.6f}\n")
        f.write(f"  标准差: {sims_np.std():.6f}\n")
        f.write(f"  中位数: {np.median(sims_np):.6f}\n\n")
        
        # 预测准确率统计
        predictions = torch.argmax(sims, dim=1)
        correct = (predictions == labels).sum().item()
        total = labels.shape[0]
        accuracy = correct / total * 100
        
        f.write("预测准确率统计:\n")
        f.write(f"  Top-1 准确率: {accuracy:.2f}% ({correct}/{total})\n")
        
        # Top-k准确率
        topk_correct = 0
        for i in range(num_samples):
            topk_preds = torch.topk(sims[i], top_k)[1]
            if labels[i] in topk_preds:
                topk_correct += 1
        topk_accuracy = topk_correct / total * 100
        f.write(f"  Top-{top_k} 准确率: {topk_accuracy:.2f}% ({topk_correct}/{total})\n\n")
        
        # 每个类别的统计
        f.write("各类别预测统计:\n")
        for class_id in range(num_classes):
            class_mask = (labels == class_id)
            if class_mask.sum() > 0:
                class_predictions = predictions[class_mask]
                class_correct = (class_predictions == class_id).sum().item()
                class_total = class_mask.sum().item()
                class_acc = class_correct / class_total * 100 if class_total > 0 else 0
                f.write(f"  类别{class_id:3d}: {class_acc:6.2f}% ({class_correct:3d}/{class_total:3d})\n")
    
    # 4. 保存简化版本（仅预测结果）
    print("正在保存简化预测结果...")
    with open('video_sentence_fusion/sentence_sims_predictions_only.txt', 'w') as f:
        f.write("# 预测结果（简化版）\n")
        f.write("# 格式: 样本索引 真实标签 预测标签 最大置信度\n")
        f.write("# " + "="*80 + "\n\n")
        
        for i in range(num_samples):
            true_label = labels[i].item()
            predicted_label = torch.argmax(sims[i]).item()
            max_confidence = torch.max(sims[i]).item()
            
            f.write(f"{i:4d} {true_label:3d} {predicted_label:3d} {max_confidence:.6f}\n")
    
    print("\n文件保存完成！")
    print("生成的文件:")
    print("  1. sentence_sims_full_matrix.txt - 完整相似度矩阵")
    print(f"  2. sentence_sims_top_predictions.txt - Top-{top_k}预测结果")
    print("  3. sentence_sims_statistics.txt - 统计信息")
    print("  4. sentence_sims_predictions_only.txt - 简化预测结果")

def quick_check_sims():
    """
    快速查看前几个样本的内容
    """
    try:
        sims = torch.load('video_sentence_fusion/k400_sentence_sims.pt')
        labels = torch.load('video_sentence_fusion/k400_sentence_labels.pt')
        
        # 将张量移到CPU（如果在GPU上）
        if sims.is_cuda:
            sims = sims.cpu()
        if labels.is_cuda:
            labels = labels.cpu()
        
        num_classes = sims.shape[1]
        show_scores = min(5, num_classes)  # 显示前5个或全部（如果少于5个）
        
        print(f"快速查看前5个样本 (总共{num_classes}个类别):")
        print("样本索引 | 真实标签 | 预测标签 | 最大置信度 | 前{}个置信度值".format(show_scores))
        print("-" * (80 + show_scores * 10))
        
        for i in range(min(5, sims.shape[0])):
            true_label = labels[i].item()
            predicted_label = torch.argmax(sims[i]).item()
            max_confidence = torch.max(sims[i]).item()
            
            # 显示前几个置信度值
            first_scores = sims[i][:show_scores].numpy()
            scores_str = ' '.join([f"{score:.6f}" for score in first_scores])
            
            print(f"   {i:3d}   |    {true_label:3d}    |    {predicted_label:3d}    | {max_confidence:8.6f} | {scores_str}")
        
        print(f"\n总共有 {sims.shape[0]} 个样本，每个样本有 {sims.shape[1]} 个类别的置信度分数")
        
    except Exception as e:
        print(f"快速查看时出错: {e}")

if __name__ == "__main__":
    print("选择操作:")
    print("1. 快速查看前几个样本")
    print("2. 保存所有内容到txt文件")
    
    choice = input("请输入选择 (1 或 2): ").strip()
    
    if choice == "1":
        quick_check_sims()
    elif choice == "2":
        save_sims_to_txt()
    else:
        print("无效选择，执行快速查看...")
        quick_check_sims()
