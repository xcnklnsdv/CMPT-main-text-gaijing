# from modules.maple import CustomCLIP
from clip import clip
import torch

# clip_model, clip_state_dict = clip.load(
#         "ViT-B/16",
#         device='cpu',jit=False,
#         internal_modeling=False,
#         T=16,
#         dropout=0,
#         emb_dropout=0.0,
#         pretrain=True,
#         joint_st = False)
# with open('/home/stu_a/BIKE-main/clip_structure.txt','w') as file:
#     # 假设 clip_model 是一个 CLIP 对象
#     file.write(str(clip_model) + '\n')
# from datasets.video import Video_dataset
# train_data = Video_dataset(
#     "/home/stu_a/BIKE-main/datasets/Chmdb51", "/home/stu_a/BIKE-main/lists/hmdb51/train_rgb_split_1.txt",
#     "/home/stu_a/BIKE-main/lists/hmdb51/hmdb51_labels.csv", num_segments=16,
#     modality="iframe",
#     image_tmpl='image_{:06d}.jpg', random_shift=True,
#     transform=None, dense_sample=None)


# model = CustomCLIP(train_data.classes,2,"a photo of a",224,9, clip_model)
# # with open('/home/stu_a/BIKE-main/structure.txt','w') as file:
# #     file.write(str(model)+'\n')
from modules.compress import MultiModalCompressPromptLearner
mv_token = torch.randn(512, 768)
res_token = torch.randn(512, 768)
ml = MultiModalCompressPromptLearner()
#text_prompt=torch.Size([4, 512]),visual_prompt=torch.Size([4, 768]),text_deep_prompts=8=torch.Size([4, 512]),visual_deep_prompts=8=torch.Size([4, 768]),cross_prompts=9=torch.Size([512, 8])
#text_prompt=<class 'torch.Tensor'>,visual_prompt=<class 'torch.Tensor'>,text_deep_prompts=<class 'list'>,visual_deep_prompts=<class 'list'>,cross_prompts=<class 'list'>
text_prompt, visual_prompt, text_deep_prompts, visual_deep_prompts,cross_prompts = ml(mv_token,res_token)
print(f'text_prompt={text_prompt.shape},visual_prompt={visual_prompt.shape},text_deep_prompts={len(text_deep_prompts)}={text_deep_prompts[0].shape},visual_deep_prompts={len(visual_deep_prompts)}={visual_deep_prompts[0].shape},cross_prompts={len(cross_prompts)}={cross_prompts[0].shape}')