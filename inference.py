import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms
from models import build_model
import numpy as np

# 定义图像预处理变换
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def load_image(image_path):
    """加载并预处理图像"""
    image = Image.open(image_path).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0)  # 添加批次维度
    return image

def inference(image_path, model_path):
    """使用预训练模型进行推理"""
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 构建模型
    args = argparse.Namespace()
    # 设置模型参数
    args.backbone = 'CLIP:ViT-L/14'
    args.clip_path = '/Path/to/ViT-L-14.pt'  # 这里需要修改为实际的CLIP模型路径
    args.n_ctx = 2
    args.prompt_depth = 9
    args.image_size = 224
    args.vision_width = 1024
    args.vit_adapter_list = [3, 7, 11, 15, 19, 23]
    args.text_adapter_list = []
    args.condition = False
    args.gate = False
    args.tta = False
    args.smooth = False
    args.use_contrast = False
    args.loss_adapter = 1.0
    args.loss_contrast = 1.0
    args.loss_condition = 1.0
    
    # 构建模型
    model = build_model(args)
    model = model.to(device)
    
    # 加载预训练权重
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    # 加载图像
    image = load_image(image_path).to(device)
    
    # 推理
    with torch.no_grad():
        output = model(image)
        probability = torch.sigmoid(output).item()
    
    # 结果解释
    if probability > 0.5:
        result = f"这张图片是AI生成的假图，置信度: {probability:.2f}"
    else:
        result = f"这张图片是真实的，置信度: {1 - probability:.2f}"
    
    return result, probability

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True, help='待检测图像的路径')
    parser.add_argument('--model_path', type=str, required=True, help='预训练模型的路径')
    args = parser.parse_args()
    
    result, probability = inference(args.image_path, args.model_path)
    print(result)
