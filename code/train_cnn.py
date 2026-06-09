"""
手写字符识别 CNN 多分类训练脚本
数据集：English Handwritten Characters Dataset（62类，每类55张）
划分规则：
  训练集 - 每类第 001~045 张（共 45 张 × 62 类 = 2790 张）
  验证集 - 每类第 046~050 张（共  5 张 × 62 类 =  310 张）
  测试集 - 每类第 051~055 张（共  5 张 × 62 类 =  310 张）
"""

import os
import re
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Kaggle Notebook 显示图片用
try:
    from IPython.display import display, Image as IPImage
    HAS_IPYTHON = True
except ImportError:
    HAS_IPYTHON = False

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report

NumWorkers = os.cpu_count() // 2  # 比如 8核 → 4
# ─────────────────────────────────────────────
# 0. 全局配置
# ─────────────────────────────────────────────
DATA_PATH    = "./dataset/English-Handwritten-Characters-Dataset"
CSV_PATH     = os.path.join(DATA_PATH, "english.csv")
SAVE_DIR     = "./output"
os.makedirs(SAVE_DIR, exist_ok=True)

BATCH_SIZE   = 64
EPOCHS       = 100
LR           = 1e-3
IMG_SIZE     = 64
NUM_CLASSES  = 62
WEIGHT_DECAY = 5e-4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {DEVICE}")


# ─────────────────────────────────────────────
# 1. 按文件编号划分数据集
# ─────────────────────────────────────────────
def split_by_index(csv_path):
    """
    根据图片文件名中的样本序号（001-055）进行划分：
      001-045 → 训练集
      046-050 → 验证集
      051-055 → 测试集
    """
    df = pd.read_csv(csv_path)

    def get_sample_id(img_path):
        # 文件名格式: Img/imgXXX-YYY.png，提取 YYY
        match = re.search(r'-(\d{3})\.png$', img_path)
        return int(match.group(1)) if match else -1

    df["sample_id"] = df["image"].apply(get_sample_id)

    train_df = df[df["sample_id"] <= 45].reset_index(drop=True)
    val_df   = df[(df["sample_id"] >= 46) & (df["sample_id"] <= 50)].reset_index(drop=True)
    test_df  = df[df["sample_id"] >= 51].reset_index(drop=True)

    print(f"[Info] 训练集: {len(train_df)} 张 | 验证集: {len(val_df)} 张 | 测试集: {len(test_df)} 张")
    return train_df, val_df, test_df


# ─────────────────────────────────────────────
# 2. 统一标签映射（按原始 label 排序）
# ─────────────────────────────────────────────
def build_label_map(csv_path):
    df = pd.read_csv(csv_path)
    all_labels = sorted(df["label"].unique(),
                        key=lambda x: (str(type(x)), str(x)))  # 数字 → 大写 → 小写
    label_to_idx = {lbl: idx for idx, lbl in enumerate(all_labels)}
    idx_to_label = {idx: lbl for lbl, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


# ─────────────────────────────────────────────
# 3. 自定义 Dataset
# ─────────────────────────────────────────────
class HandwrittenDataset(Dataset):
    def __init__(self, dataframe, data_path, label_to_idx, transform=None):
        self.df           = dataframe.reset_index(drop=True)
        self.data_path    = data_path
        self.label_to_idx = label_to_idx
        self.transform    = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.data_path, self.df.iloc[idx]["image"])
        image    = Image.open(img_path).convert("RGB")
        label    = self.df.iloc[idx]["label"]
        label_id = self.label_to_idx[label]

        if self.transform:
            image = self.transform(image)
        return image, label_id


# ─────────────────────────────────────────────
# 4. 数据变换
# ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),

    # 几何变换（增强）
    transforms.RandomRotation(15),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.15, 0.15),
        shear=15,
        scale=(0.85, 1.15)
    ),

    # 透视变换
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),

    # 标准化
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),

    # 随机擦除
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# 5. ResNet 模型定义
# ─────────────────────────────────────────────

class PreActBasicBlock(nn.Module):
    """Pre-activation BasicBlock with dropout"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.1):
        super().__init__()
        # 主路径：BN -> ReLU -> Conv -> BN -> ReLU -> Conv
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)

        # 残差连接（处理维度不匹配）
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(x))
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        out = self.dropout(out)
        out = self.conv2(out)
        out += self.shortcut(identity)
        return out


class ResNet(nn.Module):
    """ResNet for handwritten character recognition (62 classes)"""

    def __init__(self, block, layers, num_classes=62, dropout=0.1):
        super().__init__()
        self.in_channels = 64

        # 初始卷积层：64x64 -> 16x16
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )

        # 残差阶段：16x16 -> 8x8 -> 4x4 -> 2x2
        self.stage1 = self._make_stage(block, 64, layers[0], 1, dropout)
        self.stage2 = self._make_stage(block, 128, layers[1], 2, dropout)
        self.stage3 = self._make_stage(block, 256, layers[2], 2, dropout)
        self.stage4 = self._make_stage(block, 512, layers[3], 2, dropout)

        # 分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_stage(self, block, out_channels, num_blocks, stride, dropout):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, dropout))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels, 1, dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet26(num_classes=62, dropout=0.1):
    """ResNet-26: [2, 3, 3, 4] blocks, suitable for small datasets"""
    return ResNet(PreActBasicBlock, [2, 3, 3, 4], num_classes, dropout)


# ─────────────────────────────────────────────
# 6. 训练与验证
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = torch.max(outputs, 1)
        correct += (pred == labels).sum().item()
        total   += labels.size(0)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        _, pred = torch.max(outputs, 1)
        correct += (pred == labels).sum().item()
        total   += labels.size(0)

    return total_loss / len(loader), correct / total


def train(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc   = 0.0
    best_val_loss  = float("inf")
    best_weights   = None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        scheduler.step()  # 余弦退火调度器，无需传递 loss

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        # 保存验证准确率最高的权重（loss 相同时选 loss 更低的）
        if va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc  = va_acc
            best_val_loss = va_loss
            best_weights  = copy.deepcopy(model.state_dict())

        print(f"Epoch [{epoch:>3}/{epochs}] "
              f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc*100:.2f}% | "
              f"Val   Loss: {va_loss:.4f}  Acc: {va_acc*100:.2f}%"
              + (" ← best" if va_acc == best_val_acc else ""))

    print(f"\n[Info] 最佳验证准确率: {best_val_acc*100:.2f}%")
    return history, best_weights


# ─────────────────────────────────────────────
# 7. 显示图片（Kaggle Notebook）
# ─────────────────────────────────────────────
def show_image(image_path, title=None):
    """在 Kaggle Notebook 中显示生成的图片"""
    if not HAS_IPYTHON:
        return
    if title:
        print(f"[Display] {title}")
    display(IPImage(filename=image_path, width=800))


# ─────────────────────────────────────────────
# 8. 绘制 Loss / Acc 曲线
# ─────────────────────────────────────────────
def plot_history(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#2196F3")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#F44336", linestyle="--")
    axes[0].set_title("Loss Curve", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a*100 for a in history["train_acc"]], label="Train Acc", color="#4CAF50")
    axes[1].plot(epochs, [a*100 for a in history["val_acc"]],   label="Val Acc",   color="#FF9800", linestyle="--")
    axes[1].set_title("Accuracy Curve", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Training History", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] 训练曲线 → {save_path}")


# ─────────────────────────────────────────────
# 9. 混淆矩阵（最佳模型在测试集上）
# ─────────────────────────────────────────────
@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(y_true, y_pred, idx_to_label, save_path):
    cm = confusion_matrix(y_true, y_pred)
    labels = [str(idx_to_label[i]) for i in range(NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(22, 20))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.3, linecolor="gray",
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title("Confusion Matrix (Test Set — Best Model)", fontsize=15, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] 混淆矩阵 → {save_path}")


# ─────────────────────────────────────────────
# 11. 展示测试集预测示例
# ─────────────────────────────────────────────
def plot_sample_predictions(model, dataset, idx_to_label, save_path, num_samples=16):
    """展示模型在测试集上的预测结果示例"""
    model.eval()
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        img, label_id = dataset[idx]
        # 反标准化用于显示
        img_display = img * 0.5 + 0.5
        img_display = img_display.permute(1, 2, 0).cpu().numpy()

        with torch.no_grad():
            img_input = img.unsqueeze(0).to(DEVICE)
            pred_id = model(img_input).argmax(1).item()

        true_label = str(idx_to_label[label_id])
        pred_label = str(idx_to_label[pred_id])
        color = "green" if label_id == pred_id else "red"

        axes[i].imshow(img_display)
        axes[i].set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=10)
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] 预测示例 → {save_path}")


# ─────────────────────────────────────────────
# 10. 主流程
# ─────────────────────────────────────────────
def main():
    torch.set_num_threads(os.cpu_count())        # 用满所有核心做矩阵运算
    # torch.backends.quantized.engine = 'qnnpack'  # CPU 推理优化引擎

    # ── 划分数据 ──────────────────────────────
    train_df, val_df, test_df = split_by_index(CSV_PATH)
    label_to_idx, idx_to_label = build_label_map(CSV_PATH)

    # ── 数据集 & 加载器 ───────────────────────
    train_ds = HandwrittenDataset(train_df, DATA_PATH, label_to_idx, train_transform)
    val_ds   = HandwrittenDataset(val_df,   DATA_PATH, label_to_idx, val_transform)
    test_ds  = HandwrittenDataset(test_df,  DATA_PATH, label_to_idx, val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=False)

    # ── 模型 / 损失 / 优化器 ──────────────────
    model     = resnet26(num_classes=NUM_CLASSES, dropout=0.15).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 添加 Label Smoothing
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(     # 余弦退火调度器
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )

    # 打印模型参数量
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Info] 模型可训练参数: {n_params:,}")

    # ── 训练 ──────────────────────────────────
    history, best_weights = train(
        model, train_loader, val_loader,
        criterion, optimizer, scheduler, EPOCHS
    )

    # ── 保存最佳模型权重 ──────────────────────
    weight_path = os.path.join(SAVE_DIR, "best_model.pth")
    torch.save({
        "model_state_dict": best_weights,
        "label_to_idx":     label_to_idx,
        "idx_to_label":     idx_to_label,
        "num_classes":      NUM_CLASSES,
        "img_size":         IMG_SIZE,
    }, weight_path)
    print(f"[Saved] 模型权重 → {weight_path}")

    # ── 绘制训练曲线 ──────────────────────────
    curve_path = os.path.join(SAVE_DIR, "training_curves.png")
    plot_history(history, curve_path)
    show_image(curve_path, "Training Curves")

    # ── 用最佳权重在测试集评估 ────────────────
    model.load_state_dict(best_weights)
    y_true, y_pred = get_predictions(model, test_loader)

    test_acc = (y_true == y_pred).mean()
    print(f"\n[Result] 测试集准确率: {test_acc*100:.2f}%")
    print("\n分类报告（每类精确率/召回率/F1）:")
    print(classification_report(
        y_true, y_pred,
        target_names=[str(idx_to_label[i]) for i in range(NUM_CLASSES)]
    ))

    # ── 绘制混淆矩阵 ──────────────────────────
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, idx_to_label, cm_path)
    show_image(cm_path, "Confusion Matrix")

    # ── 展示测试集预测示例 ──────────────────────────
    if HAS_IPYTHON:
        plot_sample_predictions(model, test_ds, idx_to_label, os.path.join(SAVE_DIR, "sample_predictions.png"))
        show_image(os.path.join(SAVE_DIR, "sample_predictions.png"), "Sample Predictions")

    print("\n[Done] 所有结果已保存至 ./output/")


if __name__ == "__main__":
    main()