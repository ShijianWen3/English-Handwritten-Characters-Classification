"""
code transfered from kaggle URL: https://www.kaggle.com/code/icrybaby/character-classification-neural-network
"""
import numpy as np
import pandas as pd
import random
import os
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

data_path = "./dataset/English-Handwritten-Characters-Dataset"

dataset = pd.read_csv(data_path + '/english.csv')
rand = random.sample(range(len(dataset)), 500)
validation_set = pd.DataFrame(dataset.iloc[rand, :].values, columns=['image', 'label'])
dataset.drop(rand, inplace=True)

rand = random.sample(range(len(validation_set)), 5)
test_set = pd.DataFrame(validation_set.iloc[rand, :].values, columns=['image', 'label'])
validation_set.drop(rand, inplace=True)

print(test_set)


# 自定义 Dataset
class HandwrittenDataset(Dataset):
    def __init__(self, dataframe, data_path, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_path = data_path
        self.transform = transform

        # 获取所有唯一标签并创建映射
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


# 数据增强和预处理
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomAffine(degrees=0, shear=20),  # shear_range=0.2
    transforms.RandomResizedCrop(64,scale=(0.8, 1.0)),  # zoom_range=0.2 (PyTorch 新版本)
    transforms.ToTensor(),  # 会自动归一化到 [0, 1]
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

# 创建数据集和数据加载器
train_dataset = HandwrittenDataset(dataset, data_path, transform=train_transform)
val_dataset = HandwrittenDataset(validation_set, data_path, transform=val_transform)
test_dataset = HandwrittenDataset(test_set, data_path, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# 定义 CNN 模型
class CNN(nn.Module):
    def __init__(self, num_classes=62):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 30, kernel_size=3, padding=1)  # input_shape=[64, 64, 3]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(30, 30, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(30, 30, kernel_size=3, padding=1)

        self.flatten = nn.Flatten()

        # 计算全连接层的输入大小
        # 输入 64x64 -> pool后 32x32 -> pool后 16x16 -> pool后 8x8
        self.fc1 = nn.Linear(30 * 8 * 8, 600)
        self.fc2 = nn.Linear(600, num_classes)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = self.relu(self.conv3(x))
        x = self.pool(x)

        x = self.flatten(x)

        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))  # 原代码使用 sigmoid

        return x


# 初始化模型
num_classes = len(train_dataset.labels)
model = CNN(num_classes=num_classes).to(device)

# 损失函数和优化器
criterion = nn.BCELoss()  # 因为使用了 sigmoid
optimizer = optim.Adam(model.parameters())


# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=30):
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 转换标签为 one-hot 编码
            labels_one_hot = torch.zeros(labels.size(0), num_classes).to(device)
            labels_one_hot.scatter_(1, labels.unsqueeze(1), 1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels_one_hot)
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

                labels_one_hot = torch.zeros(labels.size(0), num_classes).to(device)
                labels_one_hot.scatter_(1, labels.unsqueeze(1), 1)

                outputs = model(images)
                loss = criterion(outputs, labels_one_hot)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        print(f'Epoch [{epoch+1}/{epochs}], '
              f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {100*train_correct/train_total:.2f}%, '
              f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {100*val_correct/val_total:.2f}%')


# 训练模型
train_model(model, train_loader, val_loader, criterion, optimizer, epochs=30)


# 预测
print("Label mapping: ", train_dataset.label_to_idx)
model.eval()
predictions = []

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
    image = plt.imread(os.path.join(data_path, test_set.iloc[i, 0]))
    plt.title(f"Predicted: {idx_to_label.get(predictions[i], 'error')}")
    plt.imshow(image)
    plt.show()
