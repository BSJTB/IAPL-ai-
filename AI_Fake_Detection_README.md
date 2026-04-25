# AI假图检测系统

## 项目背景

随着AI图像生成技术的快速发展，特别是ChatGPT发布的Image 2.0模型，生成的图像越来越真实，难以辨别。为了应对这一挑战，我们基于IAPL（Image-Adaptive Prompt Learning）模型构建了一个AI假图检测系统，专门用于检测AI生成的假图，特别是在网恋场景中可能出现的照骗现象。

## 项目结构

```
/workspace/
├── models/             # 模型相关代码
├── utils/              # 工具函数
├── templates/          # Flask应用的HTML模板
├── inference.py        # 单张图片推理脚本
├── app.py              # Flask Web应用
└── AI_Fake_Detection_README.md  # 本说明文件
```

## 环境设置

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 下载预训练模型：

从ModelScope下载预训练模型：[IAPL_pretrain](https://modelscope.cn/models/yihengli/IAPL_pretrain)

3. 下载CLIP模型：

从OpenAI下载CLIP模型：[ViT-L/14](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt)

## 使用方法

### 方法1：使用命令行工具检测单张图片

```bash
python inference.py --image_path /path/to/image.jpg --model_path /path/to/pretrained_model.pth
```

### 方法2：使用Web应用检测图片

1. 启动Web应用：

```bash
python app.py --model_path /path/to/pretrained_model.pth
```

2. 在浏览器中访问 `http://localhost:5000`

3. 上传图片并点击"检测"按钮

4. 查看检测结果

## 模型说明

本系统使用的IAPL模型基于CLIP（ViT-L/14）作为 backbone，通过图像自适应提示学习（Image-Adaptive Prompt Learning）来提高模型的泛化能力。该模型在多个数据集上取得了优异的性能：

- UniversalFakeDetect: mACC=95.61%, mAP=99.32%
- GenImage: mACC=96.7%, mAP=99.5%
- Chameleon: mACC=75.09%, mAP=64.69%

## 注意事项

1. 模型路径设置：
   - 在 `inference.py` 和 `app.py` 中，需要修改 `args.clip_path` 为实际的CLIP模型路径

2. 性能考虑：
   - 模型基于CLIP ViT-L/14，推理时需要较大的内存
   - 建议在GPU环境下运行以获得更快的推理速度

3. 结果解释：
   - 置信度越高，模型对检测结果的信心越大
   - 对于接近0.5的置信度，结果可能不太可靠，建议结合其他方法进行判断

## 应用场景

1. 网恋照骗检测：帮助用户识别对方是否使用AI生成的假照片
2. 社交媒体内容审核：检测平台上的AI生成内容
3. 新闻媒体验证：验证新闻图片的真实性
4. 法律证据验证：辅助判断图片证据的真实性

## 未来改进方向

1. 集成更多的AI生成图像检测方法，提高检测准确率
2. 开发移动应用，方便用户随时进行检测
3. 增加批量检测功能，提高检测效率
4. 优化模型，减少推理时间和内存占用

## 引用

如果您使用了本系统或相关代码，请引用以下论文：

```
@article{li2025towards,
  title={Towards Generalizable AI-Generated Image Detection via Image-Adaptive Prompt Learning},
  author={Li, Yiheng and Tan, Zichang and Xu, Guoqing and Lei, Zhen and Zhou, Xu and Yang, Yang},
  journal={arXiv preprint arXiv:2508.01603},
  year={2025}
}
```
