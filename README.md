# English Handwritten Characters Classification

基于 PyTorch ResNet18 的英文字符手写识别项目，对 62 类字符（数字、大写字母、小写字母）进行分类。

## 项目简介

本项目实现了一个高精度的手写字符识别系统，使用 ResNet18 作为骨干网络，并结合了多种先进的深度学习技术，包括 MixUp 数据增强、自动混合精度训练、TTA（测试时增强）等，以提升模型性能和泛化能力。

## 数据集

使用 [English Handwritten Characters Dataset](https://www.kaggle.com/datasets/dhruvildave/english-handwritten-characters-dataset) 数据集：

- **类别数量**：62 类（0-9 数字、A-Z 大写字母、a-z 小写字母）
- **总样本数**：3,410 张图片（每类 55 张）
- **图片格式**：PNG 灰度图
- **数据划分**：
  - 训练集：2,790 张（每类 45 张）
  - 验证集：310 张（每类 5 张）
  - 测试集：310 张（每类 5 张）

## 模型架构

使用 torchvision 的 ResNet18 作为骨干网络，并针对灰度图进行了修改：

- **输入通道**：修改第一层卷积从 3 通道到 1 通道（灰度图）
- **预训练权重**：使用 ImageNet 预训练权重，将 RGB 3 通道权重平均合并为灰度 1 通道
- **输出类别**：修改最后一层全连接层为 62 类
- **可训练参数**：约 11.2M

## 技术特性

### 数据增强

- **几何变换**：随机旋转（±15°）、随机仿射变换（平移、剪切、缩放）
- **透视变换**：随机透视变换（扭曲度 0.2）
- **随机擦除**：以 30% 概率随机擦除部分区域
- **MixUp**：50% 概率应用 MixUp 数据增强（alpha=0.2）

### 训练优化

- **优化器**：AdamW（weight_decay=5e-4）
- **学习率调度**：OneCycleLR（max_lr=1e-2，cosine 退火）
- **Label Smoothing**：CrossEntropyLoss（smoothing=0.1）
- **自动混合精度**：AMP 加速训练并减少显存占用
- **早停机制**：验证集准确率连续 15 个 epoch 未提升则停止训练

### 测试时增强（TTA）

对测试集每个样本生成 5 个增强版本（水平翻转、垂直翻转、旋转、平移），预测结果取平均，提升模型鲁棒性。

## 环境要求

```
Python >= 3.8
PyTorch >= 1.10
torchvision >= 0.11
numpy
pandas
matplotlib
seaborn
scikit-learn
Pillow
```

安装依赖：

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn Pillow
```

## 使用方法

### 1. 准备数据集

从 Kaggle 下载数据集并解压到 `./dataset/English-Handwritten-Characters-Dataset/` 目录。

### 2. 训练模型

```bash
python code/train_cnn.py
```

训练过程会自动保存：
- 最佳模型权重：`./output/best_model.pth`
- 训练曲线：`./output/training_curves.png`
- 混淆矩阵：`./output/confusion_matrix.png`
- 预测示例：`./output/sample_predictions.png`

### 3. 模型推理

```python
import torch
from torchvision import transforms
from PIL import Image

# 加载模型
checkpoint = torch.load('./output/best_model.pth')
model = build_resnet18(num_classes=62)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 预测单张图片
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

img = Image.open('your_image.png').convert('L')
img_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    pred = model(img_tensor).argmax(1).item()
    label = checkpoint['idx_to_label'][pred]
    print(f'Predicted label: {label}')
```

## 项目结构

```
classification/
├── code/
│   └── train_cnn.py          # 训练脚本
├── dataset/                   # 数据集目录（需自行下载）
│   └── English-Handwritten-Characters-Dataset/
│       ├── Img/              # 图片文件夹
│       └── english.csv       # 标签文件
├── output/                    # 输出目录（自动生成）
│   ├── best_model.pth        # 最佳模型权重
│   ├── training_curves.png   # 训练曲线
│   ├── confusion_matrix.png  # 混淆矩阵
│   └── sample_predictions.png # 预测示例
├── .gitignore
└── README.md
```

## 结果展示

训练过程中会生成以下可视化结果：

- **训练曲线**：展示训练和验证集上的 Loss 和 Accuracy 变化
- **混淆矩阵**：展示模型在测试集上各类别的分类效果
- **预测示例**：展示测试集上的部分预测结果（正确为绿色，错误为红色）

## 性能指标

- **测试集准确率（普通预测）**：约 XX%
- **测试集准确率（TTA）**：约 XX%（使用 5 次 TTA 增强）

（具体数值请运行训练后查看）

## 参考

- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [MixUp Paper](https://arxiv.org/abs/1710.09412)
- [English Handwritten Characters Dataset](https://www.kaggle.com/datasets/dhruvildave/english-handwritten-characters-dataset)

## License

MIT License
