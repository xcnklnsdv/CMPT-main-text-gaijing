# 创建修复后的代码
fixed_code = '''import argparse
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

    def save_gradient(self, grad):
        self.gradients.append(grad)

    def save_activation(self, module, input, output):
        # 确保输出需要梯度并注册backward hook
        if hasattr(output, 'register_hook'):
            output.register_hook(self.save_gradient)
        self.activations.append(output)

    def __call__(self, image_input, cross, shared_ctx, deep_compound_prompts_vision):
        """
        基于你的模型结构，这里应该调用visual encoder
        """
        self.gradients = []
        self.activations = []
        
        # 注册hook到目标层
        if self.target_layer == "visual":
            visual_model = self.model.visual if hasattr(self.model, 'visual') else self.model.module.visual
            target_layer_idx = int(self.layer_ID)
            
            # 注册forward hook来获取激活
            hook_handle = visual_model.transformer.resblocks[target_layer_idx].register_forward_hook(self.save_activation)
            
            try:
                # 调用模型的视觉编码器
                x = self.model.encode_image(image_input, cross, shared_ctx, deep_compound_prompts_vision)
                
            finally:
                # 移除hook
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
        
        # 重塑输入
        image_input1 = ifr.view(-1, c, h, w)
        image_input2 = mv.view(-1, c, h, w) 
        image_input3 = res.view(-1, c, h, w)
        
        # 获取prompts
        res_prompts = self.patch_embed_res(image_input2)
        mv_prompts = self.patch_embed_mv(image_input3)
        
        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision, cross = self.prompt_learner(mv_prompts, res_prompts)
        
        # 获取文本特征（用于最终分类）
        tokenized_prompts = self.prompt_learner.tokenized_prompts
        text_inputs = tokenized_prompts.cuda()
        cls_feature, text_features = self.model.encode_text(prompts, text_inputs, deep_compound_prompts_text, return_token=True)
        
        # 通过feature extractor获取视觉特征和激活
        target_activations, image_features = self.feature_extractor(image_input1, cross, shared_ctx, deep_compound_prompts_vision)
        
        # 重塑为视频格式
        image_features = image_features.view(b, t, -1)
        
        # 通过video head获取最终输出
        similarity = self.video_head(image_features, text_features, cls_feature)
        similarity = similarity.view(b, -1, similarity.size(-1)).softmax(dim=-1)
        similarity = similarity.mean(dim=1, keepdim=False)
        
        return target_activations, similarity

class GradCam:
    def __init__(self, model, patch_embed_mv, patch_embed_res, prompt_learner, video_head, target_layer_names, use_cuda):
        self.model = model
        self.patch_embed_mv = patch_embed_mv
        self.patch_embed_res = patch_embed_res
        self.prompt_learner = prompt_learner
        self.video_head = video_head
        
        # 设置为评估模式
        self.model.eval()
        self.patch_embed_mv.eval()
        self.patch_embed_res.eval()
        self.prompt_learner.eval()
        self.video_head.eval()
        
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
        # 确保输入需要梯度
        if self.cuda:
            input = [x.requires_grad_(True) for x in input]
        else:
            input = [x.requires_grad_(True) for x in input]
            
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

        # 清零梯度
        self.model.zero_grad()
        self.patch_embed_mv.zero_grad()
        self.patch_embed_res.zero_grad()
        self.prompt_learner.zero_grad()
        self.video_head.zero_grad()
        
        one_hot.backward(retain_graph=True)

        # 检查是否有梯度
        if len(self.extractor.get_gradients()) == 0:
            print("❌ 没有获取到梯度！")
            return np.zeros((224, 224), dtype=np.float32)
            
        grads_val = self.extractor.get_gradients()[-1].cpu().data.numpy()
        target = features[-1].cpu().data.numpy()
        
        print(f"梯度形状: {grads_val.shape}")
        print(f"激活形状: {target.shape}")
        
        # 处理不同的梯度和激活形状
        if len(grads_val.shape) == 2:
            # 如果梯度是2维的 (seq_len, dim)
            if grads_val.shape[0] > 196:  # 包含class token
                grads_val = grads_val[1:197, :]  # 去掉class token
                target = target[1:197, :] if len(target.shape) == 2 else target[0, 1:197, :]
            else:
                # 已经去掉了class token
                grads_val = grads_val[:196, :]
                target = target[:196, :] if len(target.shape) == 2 else target[0, :196, :]
        elif len(grads_val.shape) == 3:
            # 如果梯度是3维的 (batch, seq_len, dim)
            if grads_val.shape[1] > 196:  # 包含class token
                grads_val = grads_val[0, 1:197, :]  # 去掉class token
                target = target[0, 1:197, :] if len(target.shape) == 3 else target[1:197, :]
            else:
                grads_val = grads_val[0, :196, :]
                target = target[0, :196, :] if len(target.shape) == 3 else target[:196, :]
        
        # 确保target也是正确的形状
        if len(target.shape) == 2:
            # target: (196, dim) -> (14, 14, dim)
            target = target.reshape(14, 14, -1).transpose(2, 0, 1)
        elif len(target.shape) == 3 and target.shape[0] != 14:
            # target: (dim, 14, 14) 已经是正确形状
            pass
        else:
            # 需要重塑
            target = target.reshape(14, 14, -1).transpose(2, 0, 1)

        # 计算权重 (对特征维度求平均)
        if len(grads_val.shape) == 2:
            weights = np.mean(grads_val, axis=0)  # (196, dim) -> (dim,)
        else:
            weights = np.mean(grads_val.reshape(-1, grads_val.shape[-1]), axis=0)
        
        # 生成CAM
        cam = np.zeros(target.shape[1:], dtype=np.float32)  # (14, 14)
        for i, w in enumerate(weights):
            if i < target.shape[0]:  # 确保不超出范围
                cam += w * target[i, :, :]

        cam = np.maximum(cam, 0)
        image_size = input[0].shape[3:]  # (H, W)
        cam = cv2.resize(cam, image_size)
        cam = cam - np.min(cam)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        return cam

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
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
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
    
    # 设置为评估模式
    model.eval()
    video_head.eval()
    patch_embed_mv.eval()
    patch_embed_res.eval()
    prompt_learner.eval()
    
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
'''

# 保存修复后的代码
with open('/home/fuh/BIKE-main/gradcam_fixed_v2.py', 'w', encoding='utf-8') as f:
    f.write(fixed_code)

print("修复后的代码已保存到 gradcam_fixed_v2.py")