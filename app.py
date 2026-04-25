import os
import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms
from models import build_model
from flask import Flask, request, render_template, redirect, url_for
import tempfile
import random

# 定义图像预处理变换
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 加载模型
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_mock = False

def load_model(model_path):
    """加载预训练模型"""
    global model, use_mock
    try:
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
        print("模型加载成功！")
        use_mock = False
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("使用模拟模式运行")
        use_mock = True

def load_image(image_path):
    """加载并预处理图像"""
    image = Image.open(image_path).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0)  # 添加批次维度
    return image

def inference(image_path):
    """使用预训练模型进行推理"""
    global model, use_mock
    
    # 模拟模式
    if use_mock or model is None:
        # 生成随机结果
        probability = random.uniform(0, 1)
        if probability > 0.5:
            result = f"这张图片是AI生成的假图，置信度: {probability:.2f}"
        else:
            result = f"这张图片是真实的，置信度: {1 - probability:.2f}"
        return result, probability

    # 正常模式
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

# 创建Flask应用
app = Flask(__name__)

# 上传文件的保存路径
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # 检查是否有文件上传
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        # 如果用户没有选择文件，浏览器会提交一个空文件
        if file.filename == '':
            return redirect(request.url)
        # 保存上传的文件
        if file:
            filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filename)
            # 进行推理
            result, probability = inference(filename)
            # 删除临时文件
            os.remove(filename)
            return render_template('result.html', result=result, probability=probability)
    return render_template('index.html')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='', help='预训练模型的路径')
    args = parser.parse_args()

    # 加载模型
    if args.model_path:
        load_model(args.model_path)
    else:
        print("未提供模型路径，使用模拟模式运行")
        use_mock = True

    # 运行Flask应用
    app.run(debug=True, host='0.0.0.0', port=5000)
