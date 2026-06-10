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
from torchvision import transforms, models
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
        image    = Image.open(img_path).convert("L")  # 灰度图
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

    # 标准化（灰度图）
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),

    # 随机擦除
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),  # 灰度图
])


# ─────────────────────────────────────────────
# 5. ResNet 模型定义（使用 torchvision ResNet18）
# ─────────────────────────────────────────────

def build_resnet18(num_classes=62, pretrained=True):
    """构建适用于灰度图的 ResNet18"""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    # 修改第一层卷积：3通道 -> 1通道（灰度图）
    # 将原3通道权重平均合并为1通道
    if pretrained:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            model.conv1.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)
    else:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    # 修改最后的全连接层：1000 -> 62
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


# ─────────────────────────────────────────────
# 5.1 MixUp 数据增强
# ─────────────────────────────────────────────

def mixup_data(x, y, alpha=0.2, device='cuda'):
    """MixUp 数据增强：混合两个样本"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp 损失函数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ─────────────────────────────────────────────
# 5.2 EarlyStopping
# ─────────────────────────────────────────────

class EarlyStopping:
    """早停机制：验证损失连续 patience 个 epoch 未改善则停止"""

    def __init__(self, patience=15, min_delta=0.0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:  # mode == 'max'
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


# ─────────────────────────────────────────────
# 5.3 TTA (Test Time Augmentation)
# ─────────────────────────────────────────────

class TTATransform:
    """TTA 变换：生成多个增强版本用于测试"""

    def __init__(self, base_transform, tta_transforms=None):
        self.base_transform = base_transform
        self.tta_transforms = tta_transforms or []

    def __call__(self, img):
        images = [self.base_transform(img)]
        for t in self.tta_transforms:
            images.append(t(img))
        return torch.stack(images)


def tta_predict(model, dataset, device, n_augmentations=5):
    """TTA 预测：对每个样本进行多次增强预测并平均"""
    model.eval()

    # TTA 变换
    tta_transforms = [
        transforms.Compose([
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]),
        transforms.Compose([
            transforms.RandomVerticalFlip(p=1.0),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]),
        transforms.Compose([
            transforms.RandomRotation(10),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]),
        transforms.Compose([
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]),
    ]

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            img, label = dataset[idx]
            img_pil = Image.fromarray((img.squeeze().numpy() * 127.5 + 127.5).astype(np.uint8), mode='L')

            # 原始图像预测
            imgs = [img.unsqueeze(0).to(device)]

            # TTA 增强预测
            for t in tta_transforms[:n_augmentations - 1]:
                aug_img = t(img_pil).unsqueeze(0).to(device)
                imgs.append(aug_img)

            # 对所有增强版本预测并平均
            outputs = []
            for aug_img in imgs:
                out = model(aug_img)
                outputs.append(F.softmax(out, dim=1))

            avg_output = torch.stack(outputs).mean(dim=0)
            pred = avg_output.argmax(dim=1).item()

            all_preds.append(pred)
            all_labels.append(label)

    return np.array(all_labels), np.array(all_preds)


# ─────────────────────────────────────────────
# 6. 训练与验证
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scheduler=None, scaler=None, mixup_alpha=0.2):
    """训练一个 epoch，支持 MixUp、AMP 和 OneCycleLR"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # MixUp 数据增强（50% 概率应用）
        use_mixup = np.random.random() < 0.5 and mixup_alpha > 0
        if use_mixup:
            images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha, DEVICE)

        optimizer.zero_grad()

        # 使用 AMP 自动混合精度
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                if use_mixup:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if use_mixup:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # OneCycleLR: 每个 batch 后更新学习率
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

        # 准确率计算（仅使用原始标签）
        if use_mixup:
            correct += (outputs.argmax(1) == labels).sum().item()
        else:
            correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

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


def train(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs, use_amp=True):
    """训练函数，支持 AMP、EarlyStopping"""
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc   = 0.0
    best_val_loss  = float("inf")
    best_weights   = None
    early_stopping = EarlyStopping(patience=15, mode='max')  # 监控验证准确率

    # AMP Scaler
    scaler = torch.cuda.amp.GradScaler() if use_amp and DEVICE.type == 'cuda' else None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler)
        va_loss, va_acc = evaluate(model, val_loader, criterion)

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

        # Early Stopping
        if early_stopping(va_acc):
            print(f"\n[Early Stopping] 验证准确率连续 {early_stopping.patience} 个 epoch 未提升，停止训练")
            break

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
    model     = build_resnet18(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 添加 Label Smoothing
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # OneCycleLR 调度器（需要知道总步数）
    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR * 10, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy='cos', final_div_factor=10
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

    # 普通预测
    y_true, y_pred = get_predictions(model, test_loader)
    test_acc = (y_true == y_pred).mean()
    print(f"\n[Result] 测试集准确率（普通）: {test_acc*100:.2f}%")

    # TTA 预测（5次增强）
    print("[Info] 正在进行 TTA 预测...")
    y_true_tta, y_pred_tta = tta_predict(model, test_ds, DEVICE, n_augmentations=5)
    test_acc_tta = (y_true_tta == y_pred_tta).mean()
    print(f"[Result] 测试集准确率（TTA）: {test_acc_tta*100:.2f}%")

    # 使用 TTA 结果作为最终结果
    y_true_final, y_pred_final = y_true_tta, y_pred_tta
    print("\n分类报告（每类精确率/召回率/F1）:")
    print(classification_report(
        y_true_final, y_pred_final,
        target_names=[str(idx_to_label[i]) for i in range(NUM_CLASSES)]
    ))

    # ── 绘制混淆矩阵 ──────────────────────────
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true_final, y_pred_final, idx_to_label, cm_path)
    show_image(cm_path, "Confusion Matrix")

    # ── 展示测试集预测示例 ──────────────────────────
    if HAS_IPYTHON:
        plot_sample_predictions(model, test_ds, idx_to_label, os.path.join(SAVE_DIR, "sample_predictions.png"))
        show_image(os.path.join(SAVE_DIR, "sample_predictions.png"), "Sample Predictions")

    print("\n[Done] 所有结果已保存至 ./output/")


if __name__ == "__main__":
    main()