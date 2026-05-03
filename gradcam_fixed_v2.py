import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import sys
import os
import yaml
from dotmap import DotMap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入数据加载器
from datasets.video_lmdb import Video_dataset

class FeatureExtractor():
    """ Class for extracting activations and
    registering gradients from targetted intermediate layers """

    def __init__(self, model, target_layers):
        self.model = model
        self.target_layer, self.layer_ID = target_layers.split("_")
        self.gradients = []
        self.activations = []
        self.hook_handles = []

    def save_gradient(self, grad):
        print(f"✅ 成功保存梯度，形状: {grad.shape}, 最大值: {grad.abs().max().item():.6f}")
        self.gradients.append(grad)

    def save_activation(self, module, input, output):
        # 🔥 关键修复1：强制设置requires_grad并保存原始输出
        if isinstance(output, (list, tuple)):
            print(f"✅ 保存激活（列表类型），长度: {len(output)}")
            main_output = output[0] if len(output) > 0 else None
            if main_output is not None and hasattr(main_output, 'shape'):
                # 🔥 强制设置requires_grad
                if hasattr(main_output, 'requires_grad_'):
                    main_output = main_output.requires_grad_(True)
                print(f"   主要输出形状: {main_output.shape}, 需要梯度: {main_output.requires_grad}")
                
                # 注册梯度hook
                if hasattr(main_output, 'register_hook'):
                    handle = main_output.register_hook(self.save_gradient)
                    self.hook_handles.append(handle)
                self.activations.append(main_output)
        else:
            # 🔥 强制设置requires_grad
            if hasattr(output, 'requires_grad_'):
                output = output.requires_grad_(True)
            print(f"✅ 保存激活，形状: {output.shape}, 需要梯度: {output.requires_grad}")
            
            if hasattr(output, 'register_hook'):
                handle = output.register_hook(self.save_gradient)
                self.hook_handles.append(handle)
            self.activations.append(output)

    def cleanup_hooks(self):
        """清理所有hook"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

    def __call__(self, image_input, cross, shared_ctx, deep_compound_prompts_vision):
        """
        基于你的模型结构，这里应该调用visual encoder
        """
        self.gradients = []
        self.activations = []
        self.cleanup_hooks()
        
        print(f"FeatureExtractor输入是否需要梯度: {image_input.requires_grad}")
        
        # 🔥 关键修复2：确保输入需要梯度
        if not image_input.requires_grad:
            image_input = image_input.requires_grad_(True)
        
        # 注册hook到目标层
        if self.target_layer == "visual":
            visual_model = self.model.visual if hasattr(self.model, 'visual') else self.model.module.visual
            target_layer_idx = int(self.layer_ID)
            
            print(f"注册hook到visual层 {target_layer_idx}")
            
            # 注册forward hook来获取激活
            hook_handle = visual_model.transformer.resblocks[target_layer_idx].register_forward_hook(self.save_activation)
            
            try:
                # 🔥 关键修复3：使用torch.enable_grad()确保梯度计算
                with torch.enable_grad():
                    # 调用模型的视觉编码器
                    x = self.model.encode_image(image_input, cross, shared_ctx, deep_compound_prompts_vision)
                    print(f"视觉编码器输出形状: {x.shape}, 需要梯度: {x.requires_grad}")
                
            finally:
                # 移除forward hook（但保留backward hooks）
                hook_handle.remove()
                
        return self.activations, x

class ModelOutputs():
    """ Class for making a forward pass, and getting:
    1. The network output.
    2. Activations from intermeddiate targetted layers.
    3. Gradients from intermeddiate targetted layers. """

    def __init__(self, model, patch_embed_mv, patch_embed_res, prompt_learner, video_head, target_layers):
        self.model = model
        self.patch_embed_mv = patch_embed_mv
        self.patch_embed_res = patch_embed_res
        self.prompt_learner = prompt_learner
        self.video_head = video_head
        self.feature_extractor = FeatureExtractor(self.model, target_layers)

    def get_gradients(self):
        return self.feature_extractor.gradients

    def __call__(self, data):
        """
        基于你的验证代码逻辑进行前向传播
        """
        ifr, mv, res = data
        b, t, c, h, w = ifr.size()
        
        print(f"ModelOutputs输入形状: ifr={ifr.shape}, mv={mv.shape}, res={res.shape}")
        print(f"ModelOutputs输入是否需要梯度: ifr={ifr.requires_grad}, mv={mv.requires_grad}, res={res.requires_grad}")
        
        # 🔥 关键修复4：使用torch.enable_grad()包装整个前向传播
        with torch.enable_grad():
            # 重塑输入，确保梯度传播
            image_input1 = ifr.view(-1, c, h, w).requires_grad_(True)
            image_input2 = mv.view(-1, c, h, w).requires_grad_(True)
            image_input3 = res.view(-1, c, h, w).requires_grad_(True)
            
            print(f"重塑后是否需要梯度: img1={image_input1.requires_grad}, img2={image_input2.requires_grad}, img3={image_input3.requires_grad}")
            
            # 获取prompts
            res_prompts = self.patch_embed_res(image_input3)
            mv_prompts = self.patch_embed_mv(image_input2)
            
            print(f"Prompts是否需要梯度: res={res_prompts.requires_grad}, mv={mv_prompts.requires_grad}")
            
            prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision, cross = self.prompt_learner(mv_prompts, res_prompts)
            
            # 获取文本特征（用于最终分类）
            tokenized_prompts = self.prompt_learner.tokenized_prompts
            text_inputs = tokenized_prompts.cuda()
            
            # 🔥 关键修复5：为文本编码也启用梯度
            with torch.enable_grad():
                cls_feature, text_features = self.model.encode_text(prompts, text_inputs, deep_compound_prompts_text, return_token=True)
            
            print(f"文本特征是否需要梯度: cls={cls_feature.requires_grad}, text={text_features.requires_grad}")
            
            # 通过feature extractor获取视觉特征和激活
            target_activations, image_features = self.feature_extractor(image_input1, cross, shared_ctx, deep_compound_prompts_vision)
            
            print(f"图像特征是否需要梯度: {image_features.requires_grad}")
            
            # 重塑为视频格式
            image_features = image_features.view(b, t, -1)
            
            # 通过video head获取最终输出
            similarity = self.video_head(image_features, text_features, cls_feature)
            similarity = similarity.view(b, -1, similarity.size(-1)).softmax(dim=-1)
            similarity = similarity.mean(dim=1, keepdim=False)
            
            print(f"最终输出是否需要梯度: {similarity.requires_grad}")
            
        return target_activations, similarity

class GradCam:
    def __init__(self, model, patch_embed_mv, patch_embed_res, prompt_learner, video_head, target_layer_names, use_cuda):
        self.model = model
        self.patch_embed_mv = patch_embed_mv
        self.patch_embed_res = patch_embed_res
        self.prompt_learner = prompt_learner
        self.video_head = video_head
        
        # 🔥 关键修复6：设置为训练模式并确保所有参数需要梯度
        print("设置模型为训练模式以保持梯度传播...")
        self.model.train()
        self.patch_embed_mv.train()
        self.patch_embed_res.train()
        self.prompt_learner.train()
        self.video_head.train()
        
        # 🔥 关键修复7：递归设置所有参数需要梯度
        def set_requires_grad(module):
            for param in module.parameters():
                param.requires_grad_(True)
            for child in module.children():
                set_requires_grad(child)
        
        print("确保所有参数需要梯度...")
        set_requires_grad(self.model)
        set_requires_grad(self.patch_embed_mv)
        set_requires_grad(self.patch_embed_res)
        set_requires_grad(self.prompt_learner)
        set_requires_grad(self.video_head)
        
        self.cuda = use_cuda
        if self.cuda:
            self.model = self.model.cuda()
            self.patch_embed_mv = self.patch_embed_mv.cuda()
            self.patch_embed_res = self.patch_embed_res.cuda()
            self.prompt_learner = self.prompt_learner.cuda()
            self.video_head = self.video_head.cuda()

        self.extractor = ModelOutputs(
            self.model, self.patch_embed_mv, self.patch_embed_res, 
            self.prompt_learner, self.video_head, target_layer_names
        )

    def forward(self, input):
        return self.extractor(input)

    def __call__(self, input, index=None):
        # 🔥 关键修复8：使用torch.enable_grad()包装整个过程
        with torch.enable_grad():
            # 确保输入需要梯度
            print("确保输入需要梯度...")
            input = [x.requires_grad_(True) for x in input]
            print(f"GradCAM输入是否需要梯度: {[x.requires_grad for x in input]}")
                
            features, output = self.extractor(input)

            if index == None:
                index = np.argmax(output.cpu().data.numpy())

            one_hot = np.zeros((1, output.size()[-1]), dtype=np.float32)
            one_hot[0][index] = 1
            one_hot = torch.from_numpy(one_hot).requires_grad_(True)
            
            if self.cuda:
                one_hot = torch.sum(one_hot.cuda() * output)
            else:
                one_hot = torch.sum(one_hot * output)

            print(f"损失值: {one_hot.item():.6f}, 需要梯度: {one_hot.requires_grad}")

            # 清零梯度
            print("清零所有模型梯度...")
            self.model.zero_grad()
            self.patch_embed_mv.zero_grad()
            self.patch_embed_res.zero_grad()
            self.prompt_learner.zero_grad()
            self.video_head.zero_grad()
            
            print("开始反向传播...")
            one_hot.backward(retain_graph=True)
            print("反向传播完成")

            # 检查是否有梯度
            gradients = self.extractor.get_gradients()
            print(f"获取到 {len(gradients)} 个梯度")
            
            if len(gradients) == 0:
                print("❌ 没有获取到梯度！")
                return np.zeros((224, 224), dtype=np.float32)
                
            grads_val = gradients[-1].cpu().data.numpy()
            
            if len(features) == 0:
                print("❌ 没有获取到特征！")
                return np.zeros((224, 224), dtype=np.float32)
                
            target = features[-1].cpu().data.numpy()
            
            print(f"梯度形状: {grads_val.shape}")
            print(f"激活形状: {target.shape}")
            
            # 🔥 新的处理方法：针对你的token结构 (199, 16, 768)
            if len(grads_val.shape) == 3 and grads_val.shape[0] == 199:
                print("处理时间-空间特征张量 (199, 16, 768)...")
                print("Token结构: 1个class token + 196个patch tokens + 2个自定义tokens")
                
                # 分析梯度分布以确定重要的tokens
                grad_importance = np.abs(grads_val).mean(axis=(1, 2))  # 每个token的重要性
                print(f"Token重要性分布: min={grad_importance.min():.6f}, max={grad_importance.max():.6f}")
                print(f"Class token重要性: {grad_importance[0]:.6f}")
                print(f"Patch tokens重要性范围: {grad_importance[1:197].min():.6f} - {grad_importance[1:197].max():.6f}")
                print(f"自定义tokens重要性: {grad_importance[197:199]}")
                
                # 🔥 方法1：只使用patch tokens (传统方法)
                print("\n=== 方法1: 只使用patch tokens ===")
                patch_grads = grads_val[1:197, :, :]  # (196, 16, 768)
                patch_activations = target[1:197, :, :]  # (196, 16, 768)
                
                cam1 = self.generate_cam_from_patches(patch_grads, patch_activations, method="time_avg")
                
                # 🔥 方法2：包含自定义tokens (你的创新点)
                print("\n=== 方法2: 包含自定义tokens ===")
                # 自定义tokens可能包含重要的跨模态信息，保留它们
                enhanced_grads = grads_val[1:199, :, :]  # (198, 16, 768) - 去掉class token但保留自定义tokens
                enhanced_activations = target[1:199, :, :]  # (198, 16, 768)
                
                # 分别处理patch tokens和自定义tokens
                patch_grads_2 = enhanced_grads[:196, :, :]  # (196, 16, 768) - patch tokens
                patch_activations_2 = enhanced_activations[:196, :, :]  # (196, 16, 768)
                
                custom_grads = enhanced_grads[196:, :, :]  # (2, 16, 768) - 自定义tokens
                custom_activations = enhanced_activations[196:, :, :]  # (2, 16, 768)
                
                # 计算自定义tokens的全局重要性权重
                custom_importance = np.abs(custom_grads).mean(axis=(1, 2))  # (2,)
                custom_weight = custom_importance.sum()  # 自定义tokens的总权重
                
                print(f"自定义tokens的权重: {custom_importance}, 总权重: {custom_weight:.6f}")
                
                cam2 = self.generate_cam_from_patches(patch_grads_2, patch_activations_2, 
                                                    method="time_weighted", 
                                                    global_weight=custom_weight)
                
                # 🔥 方法3：时间注意力加权
                print("\n=== 方法3: 时间注意力加权 ===")
                cam3 = self.generate_cam_from_patches(patch_grads, patch_activations, method="time_attention")
                
                # 选择效果最好的方法
                cams = [cam1, cam2, cam3]
                cam_names = ["patch_only", "with_custom_tokens", "time_attention"]
                
                # 选择方差最大的CAM（通常表示更好的区分性）
                variances = [np.var(cam) for cam in cams]
                best_idx = np.argmax(variances)
                
                print(f"\nCAM方差比较: {[f'{name}: {var:.6f}' for name, var in zip(cam_names, variances)]}")
                print(f"选择方法: {cam_names[best_idx]}")
                
                cam = cams[best_idx]
                
                # 保存所有方法的结果用于比较
                self.save_comparison_cams(cams, cam_names, input[0].shape[3:])
                
            else:
                # 处理其他可能的形状 - 保持原有逻辑
                print(f"处理其他形状的特征张量: {grads_val.shape}")
                cam = self.handle_other_shapes(grads_val, target, input[0].shape[3:])
            
            print(f"最终CAM统计: min={cam.min():.4f}, max={cam.max():.4f}, mean={cam.mean():.4f}")
            return cam

    def generate_cam_from_patches(self, grads, activations, method="time_avg", global_weight=0.0):
        """
        从patch tokens生成CAM
        Args:
            grads: 梯度 (num_patches, time, feature_dim)
            activations: 激活 (num_patches, time, feature_dim)
            method: 处理时间维度的方法
            global_weight: 全局权重（来自自定义tokens）
        """
        if method == "time_avg":
            # 方法1: 简单时间平均
            grads_2d = np.mean(grads, axis=1)  # (196, 768)
            activations_2d = np.mean(activations, axis=1)  # (196, 768)
            
        elif method == "time_weighted":
            # 方法2: 时间加权平均，考虑全局权重
            time_importance = np.abs(grads).mean(axis=(0, 2))  # (16,) - 每个时间步的重要性
            time_weights = time_importance / (time_importance.sum() + 1e-8)
            
            # 加入全局权重的影响
            time_weights = time_weights * (1.0 + global_weight)
            
            grads_2d = np.average(grads, axis=1, weights=time_weights)  # (196, 768)
            activations_2d = np.average(activations, axis=1, weights=time_weights)  # (196, 768)
            
        elif method == "time_attention":
            # 方法3: 注意力机制加权
            # 计算每个patch在不同时间步的注意力权重
            attention_scores = np.abs(grads)  # (196, 16, 768)
            attention_weights = attention_scores / (attention_scores.sum(axis=1, keepdims=True) + 1e-8)
            
            grads_2d = (grads * attention_weights).sum(axis=1)  # (196, 768)
            activations_2d = (activations * attention_weights).sum(axis=1)  # (196, 768)
        
        # 计算权重并生成CAM
        weights = np.mean(grads_2d, axis=0)  # (768,)
        
        # 放大小梯度的影响
        weights = weights * 1000.0  # 🔥 放大系数
        
        # 重塑activations为空间格式: (196, 768) -> (768, 14, 14)
        activations_spatial = activations_2d.T.reshape(activations_2d.shape[1], 14, 14)
        
        # 生成CAM
        cam = np.zeros((14, 14), dtype=np.float32)
        for i, w in enumerate(weights):
            if i < activations_spatial.shape[0]:
                cam += w * activations_spatial[i, :, :]
        
        # 应用ReLU并归一化
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam

    def handle_other_shapes(self, grads_val, target, image_size):
        """处理其他形状的特征"""
        # 保持原有的处理逻辑
        if len(grads_val.shape) == 2:
            if grads_val.shape[0] > 196:
                grads_val = grads_val[1:197, :]
                target = target[1:197, :] if len(target.shape) == 2 else target[0, 1:197, :]
            else:
                grads_val = grads_val[:196, :]
                target = target[:196, :] if len(target.shape) == 2 else target[0, :196, :]
        
        weights = np.mean(grads_val, axis=0) * 1000.0  # 放大梯度
        
        if len(target.shape) == 2:
            target = target.T.reshape(target.shape[1], 14, 14)
        
        cam = np.zeros((14, 14), dtype=np.float32)
        for i, w in enumerate(weights):
            if i < target.shape[0]:
                cam += w * target[i, :, :]
        
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, image_size)
        cam = cam - np.min(cam)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        
        return cam

    def save_comparison_cams(self, cams, names, image_size):
        """保存不同方法的比较结果"""
        os.makedirs("./grad_cam_comparison", exist_ok=True)
        
        for i, (cam, name) in enumerate(zip(cams, names)):
            # 调整尺寸
            cam_resized = cv2.resize(cam, image_size)
            cam_resized = cam_resized - np.min(cam_resized)
            if np.max(cam_resized) > 0:
                cam_resized = cam_resized / np.max(cam_resized)
            
            # 保存为热力图
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            cv2.imwrite(f"./grad_cam_comparison/method_{i+1}_{name}.jpg", heatmap)
        
        print(f"✅ 保存了 {len(cams)} 种方法的比较结果到 ./grad_cam_comparison/")

# 保持其余代码不变...
def video_transform(frames_list):
    """
    处理视频帧列表的transform函数
    frames_list: list of numpy arrays with shape (H, W, C)
    返回: list of numpy arrays with shape (224, 224, 3)
    """
    transformed_frames = []
    
    for frame in frames_list:
        # frame是numpy数组，形状为 (H, W, C)
        # 使用OpenCV进行resize
        resized_frame = cv2.resize(frame, (224, 224))
        transformed_frames.append(resized_frame)
    
    return transformed_frames

def denormalize_video(video_tensor):
    """
    反归一化视频tensor
    video_tensor: torch.Tensor with shape (T, C, H, W)
    """
    video_tensor = video_tensor.cpu().clone()
    
    # ImageNet的归一化参数
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    
    # 反归一化: x = (x_norm * std) + mean
    video_tensor = video_tensor * std[None, :, None, None] + mean[None, :, None, None]
    
    # 转换到0-255范围
    video_tensor = torch.clamp(video_tensor * 255, 0, 255)
    
    # 转换维度顺序: (T, C, H, W) -> (T, H, W, C)
    video_tensor = video_tensor.permute(0, 2, 3, 1)
    
    return video_tensor.numpy().astype(np.uint8)

def show_cam_on_image(img, mask, path, name):
    """保存CAM可视化结果"""
    os.makedirs(path, exist_ok=True)
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    cam = heatmap + np.float32(img)
    cam = cam / np.max(cam)
    cv2.imwrite(os.path.join(path, f"{name}.jpg"), np.uint8(255 * cam))

if __name__ == '__main__':
    # 🔥 关键修复9：在开始时设置torch的梯度模式
    torch.set_grad_enabled(True)
    
    # 其余代码保持不变...
    # [这里放置完整的main函数代码，与你原来的相同]
    
    # 从YAML文件加载完整配置
    config_path = "/home/fuh/BIKE-main/configs/k400/k400_comp_vitb-16-f8_lmdb.yaml"
    
    print(f"加载配置文件: {config_path}")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # 转换为DotMap对象，方便使用点号访问
    config = DotMap(config)
    
    print("配置文件加载成功!")
    print(f"数据集: {config.data.dataset}")
    print(f"模型架构: {config.network.arch}")
    print(f"批次大小: {config.data.batch_size}")
    print(f"片段数量: {config.data.num_segments}")
    
    print("创建数据集...")
    
    # 使用配置文件中的路径创建数据集
    val_data_i = Video_dataset(
        root_path=config.data.val_root,
        list_file=config.data.val_list, 
        labels_file=config.data.label_list,
        random_shift=False, 
        num_segments=config.data.num_segments,
        modality="iframe",
        transform=video_transform,
        test_mode=True,
        dense_sample=config.data.dense,
        iframe_db_path=config.data.iframe_val_path,
        mv_db_path=config.data.mv_val_path,
        res_db_path=config.data.res_val_path
    )

    val_data_r = Video_dataset(
        root_path=config.data.val_root,
        list_file=config.data.val_list, 
        labels_file=config.data.label_list,
        random_shift=False, 
        num_segments=config.data.num_segments,
        modality="residual",
        test_mode=True,
        transform=video_transform,
        dense_sample=config.data.dense,
        iframe_db_path=config.data.iframe_val_path,
        mv_db_path=config.data.mv_val_path,
        res_db_path=config.data.res_val_path
    )

    val_data_m = Video_dataset(
        root_path=config.data.val_root,
        list_file=config.data.val_list, 
        labels_file=config.data.label_list,
        random_shift=False, 
        test_mode=True,
        num_segments=config.data.num_segments,
        modality="mv",
        transform=video_transform,
        dense_sample=config.data.dense,
        iframe_db_path=config.data.iframe_val_path,
        mv_db_path=config.data.mv_val_path,
        res_db_path=config.data.res_val_path
    )

    # 获取同一个样本的数据
    sample_idx = 100  # 你可以修改这个索引
    
    print(f"加载样本 {sample_idx}...")
    
    # 从三个数据集获取同一个样本
    iframe_data, iframe_label = val_data_i[sample_idx]  # iframe数据
    res_data, res_label = val_data_r[sample_idx]        # residual数据  
    mv_data, mv_label = val_data_m[sample_idx]          # motion vector数据
    
    # 确保标签一致
    assert iframe_label == res_label == mv_label, "Labels should be the same!"
    print(f"样本标签: {iframe_label}")
    
    # 处理图像数据用于可视化
    images = denormalize_video(iframe_data)
    source_frames = []
    
    # 创建输出目录
    os.makedirs("./source_frames", exist_ok=True)
    
    # 保存并存储帧数据
    num_frames_to_save = min(8, images.shape[0])
    for i in range(num_frames_to_save):
        frame = images[i]  # (H, W, C) in RGB
        # OpenCV使用BGR，所以需要转换
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f'./source_frames/iframe_{i}.jpg', frame_bgr)
        source_frames.append(frame)  # 保存RGB格式用于后续处理

    print(f"已保存 {num_frames_to_save} 帧图像到 ./source_frames/")

    # 加载模型
    print("加载模型...")
    
    # 导入必要的模块
    import clip
    from clip.model_maple import PatchEmbedding
    from modules.compress import MultiModalCompressPromptLearner
    from modules.video_clip import video_header
    
    # 加载checkpoint
    checkpoint_path = "/home/fuh/BIKE-main/exps/k400/ViT-B/16/30epoch_76.37/model_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    
    # 使用配置文件中的参数创建CLIP模型
    model, clip_state_dict = clip.load(
        config.network.arch,  # 从配置文件读取
        device='cpu',
        jit=False,
        internal_modeling=config.network.tm,
        T=config.data.num_segments,
        dropout=config.network.drop_out,
        emb_dropout=config.network.emb_dropout,
        pretrain=config.network.init,
        joint_st=config.network.joint_st
    )
    
    # 获取VisualTransformer的配置参数
    vision_width = model.visual.width if hasattr(model.visual, 'width') else model.visual.conv1.weight.shape[0]
    patch_size = model.visual.conv1.weight.shape[2]
    input_resolution = model.visual.input_resolution
    
    # 创建PatchEmbedding组件
    patch_embed_mv = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=3,
        emb_dropout=0.1
    )
    
    patch_embed_res = PatchEmbedding(
        input_resolution=input_resolution,
        patch_size=patch_size,
        width=vision_width,
        in_channels=3,
        emb_dropout=0.1
    )
    
    # 从CLIP模型加载权重到PatchEmbedding
    patch_embed_mv.load_clip_visual_weights(model)
    patch_embed_res.load_clip_visual_weights(model)
    
    # 使用配置文件中的参数创建video_header
    video_head = video_header(
        config.network.sim_header,
        config.network.interaction,
        clip_state_dict
    )
    
    # 创建类别列表 - 从数据集获取
    classes = val_data_i.classes
    print(f"Number of classes: {len(classes)}")
    
    # 使用完整配置创建PromptLearner
    prompt_learner = MultiModalCompressPromptLearner(config, classes, model)
    
    # 加载所有权重
    print("加载模型权重...")
    model.load_state_dict(checkpoint['model_state_dict'])
    video_head.load_state_dict(checkpoint['fusion_model_state_dict'])
    patch_embed_mv.load_state_dict(checkpoint['patch_embed_mv_state_dict'])
    patch_embed_res.load_state_dict(checkpoint['patch_embed_res_state_dict'])
    prompt_learner.load_state_dict(checkpoint['prompt_learner_state_dict'])
    
    # 移动到GPU
    if torch.cuda.is_available():
        model = model.cuda()
        video_head = video_head.cuda()
        patch_embed_mv = patch_embed_mv.cuda()
        patch_embed_res = patch_embed_res.cuda()
        prompt_learner = prompt_learner.cuda()
    
    print("模型加载完成!")
    
    # 创建GradCAM对象
    grad_cam = GradCam(
        model=model,
        patch_embed_mv=patch_embed_mv,
        patch_embed_res=patch_embed_res,
        prompt_learner=prompt_learner,
        video_head=video_head,
        target_layer_names="visual_11",  # 可视化ViT的第11层
        use_cuda=True
    )
    
    print("GradCAM对象创建完成!")

    # 准备输入数据
    inputs = [
        iframe_data.unsqueeze(0).cuda(),  # iframe
        mv_data.unsqueeze(0).cuda(),      # motion vector
        res_data.unsqueeze(0).cuda()      # residual
    ]
    
    print(f"开始生成GradCAM，目标类别: {iframe_label}")
    
    # 生成CAM
    try:
        mask = grad_cam(inputs, iframe_label)
        
        # 检查mask是否有效
        if np.all(mask == 0):
            print("⚠️  生成的mask全为0，可能没有获取到有效的梯度")
        else:
            print("✅ 成功生成GradCAM mask")
            print(f"Mask统计: min={mask.min():.4f}, max={mask.max():.4f}, mean={mask.mean():.4f}")
        
        # 可视化结果
        rgb_img = source_frames[0]
        rgb_img = cv2.resize(rgb_img, (224, 224))
        rgb_img = np.float32(rgb_img) / 255

        show_cam_on_image(rgb_img, mask, "./grad_cam", f"sample_{sample_idx}_label_{iframe_label}")
        
        print(f"✅ GradCAM可视化完成！")
        print(f"   - 样本索引: {sample_idx}")
        print(f"   - 真实标签: {iframe_label}")
        print(f"   - 可视化结果保存在: ./grad_cam/sample_{sample_idx}_label_{iframe_label}.jpg")
        
        # 可视化多帧
        print("生成多帧可视化...")
        for frame_idx in range(min(4, len(source_frames))):
            rgb_img = source_frames[frame_idx]
            rgb_img = cv2.resize(rgb_img, (224, 224))
            rgb_img = np.float32(rgb_img) / 255
            
            show_cam_on_image(rgb_img, mask, "./grad_cam", f"sample_{sample_idx}_frame_{frame_idx}_label_{iframe_label}")
        
        print(f"多帧可视化完成，共生成 {min(4, len(source_frames))} 帧")
        
    except Exception as e:
        print(f"❌ GradCAM生成失败: {str(e)}")
        import traceback
        traceback.print_exc()