"""
code transfered from kaggle URL: https://www.kaggle.com/code/marcogherbezza/handwritten-characters-computer-vision
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import os
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 数据路径
DATAPATH = './dataset/English-Handwritten-Characters-Dataset'

df = pd.read_csv(DATAPATH + '/english.csv')
df.head()

classes = df['label'].unique()
quantity = len(df['label'].unique())
print(f'\n The {quantity} Classes are: \n {classes}')

dataset = pd.read_csv(DATAPATH + '/english.csv')
rand = random.sample(range(len(dataset)), 300)
validation_set = pd.DataFrame(dataset.iloc[rand, :].values, columns=['image', 'label'])
dataset.drop(rand, inplace=True)

rand = random.sample(range(len(validation_set)), 15)
test_set = pd.DataFrame(validation_set.iloc[rand, :].values, columns=['image', 'label'])
validation_set.drop(rand, inplace=True)

print(validation_set)


# 自定义 Dataset
class HandwrittenDataset(Dataset):
    def __init__(self, dataframe, data_path, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_path = data_path
        self.transform = transform

        self.labels = sorted(dataframe['label'].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(self.labels)}

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = os.path.join(self.data_path, self.dataframe.iloc[idx, 0])
        image = Image.open(img_path).convert('RGB')
        label = self.dataframe.iloc[idx, 1]
        label_idx = self.label_to_idx[label]

        if self.transform:
            image = self.transform(image)

        return image, label_idx


# 数据增强
# 注意：shear_range=0.2 表示 0.2 弧度，约等于 11.5 度
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomAffine(
        degrees=0,
        shear=11.5,  # 0.2 弧度 ≈ 11.5 度
        translate=(0.2, 0.2),  # width/height shift
    ),
    transforms.RandomApply([transforms.RandomResizedCrop(64, scale=(0.8, 1.0))], p=0.5),  # zoom
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

# 创建数据集和数据加载器
train_dataset = HandwrittenDataset(dataset, DATAPATH, transform=train_transform)
val_dataset = HandwrittenDataset(validation_set, DATAPATH, transform=val_transform)
test_dataset = HandwrittenDataset(test_set, DATAPATH, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# 定义 CNN 模型
class CNN(nn.Module):
    def __init__(self, num_classes=62):
        super(CNN, self).__init__()

        # Block 1
        self.bn1 = nn.BatchNorm2d(3)
        self.conv1_1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)

        # Block 2
        self.bn2 = nn.BatchNorm2d(32)
        self.conv2_1 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(32, 32, kernel_size=3, padding=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.25)

        # Block 3
        self.bn3 = nn.BatchNorm2d(32)
        self.conv3_1 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv2d(32, 32, kernel_size=3, padding=0)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.25)

        # FC layers
        self.bn4 = nn.BatchNorm1d(32 * 6 * 6)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 6 * 6, 512)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Block 1
        x = self.bn1(x)
        x = self.relu(self.conv1_1(x))
        x = self.relu(self.conv1_2(x))
        x = self.pool1(x)
        x = self.dropout1(x)

        # Block 2
        x = self.bn2(x)
        x = self.relu(self.conv2_1(x))
        x = self.relu(self.conv2_2(x))
        x = self.pool2(x)
        x = self.dropout2(x)

        # Block 3
        x = self.bn3(x)
        x = self.relu(self.conv3_1(x))
        x = self.relu(self.conv3_2(x))
        x = self.pool3(x)
        x = self.dropout3(x)

        # FC layers
        x = self.flatten(x)
        x = self.bn4(x)
        x = self.relu(self.fc1(x))
        x = self.dropout4(x)
        x = self.fc2(x)
        # 注意：CrossEntropyLoss 内部已包含 softmax，不需要额外激活函数

        return x


# 初始化模型
num_classes = len(train_dataset.labels)
model = CNN(num_classes=num_classes).to(device)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()  # 配合 softmax 使用
optimizer = optim.Adam(model.parameters(), eps=0.01)


# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=50):
    history = {
        'accuracy': [], 'val_accuracy': [],
        'loss': [], 'val_loss': []
    }

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total

        history['accuracy'].append(train_acc / 100)
        history['val_accuracy'].append(val_acc / 100)
        history['loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(val_loader))

        print(f'Epoch [{epoch+1}/{epochs}], '
              f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%, '
              f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')

    return history


# 训练模型
history = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=50)

# 绘制训练历史
epochs_range = range(50)

plt.figure(figsize=(15, 15))
plt.subplot(2, 2, 1)
plt.plot(epochs_range, history['accuracy'], label='Training Accuracy')
plt.plot(epochs_range, history['val_accuracy'], label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(2, 2, 2)
plt.plot(epochs_range, history['loss'], label='Training Loss')
plt.plot(epochs_range, history['val_loss'], label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

# 保存模型
torch.save(model.state_dict(), 'model.pth')
print("Model saved to model.pth")

# 加载模型
model = CNN(num_classes=num_classes).to(device)
model.load_state_dict(torch.load('model.pth'))
model.eval()
print("Model loaded from model.pth")

# 预测
print("Label mapping: ", train_dataset.label_to_idx)
predictions = []

model.eval()
with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        predictions.extend(predicted.cpu().numpy())

# 反转标签映射
idx_to_label = {idx: label for label, idx in train_dataset.label_to_idx.items()}

print("Predicted indices: ", predictions)
for i in range(len(test_set)):
    image = plt.imread(os.path.join(DATAPATH, test_set.iloc[i, 0]))
    plt.title(f"Predicted: {idx_to_label.get(predictions[i], 'error')}")
    plt.imshow(image)
    plt.show()
