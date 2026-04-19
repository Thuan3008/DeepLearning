import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import os

# === Cấu hình ===
DATA_DIR = r"E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\data\\image"   # đường dẫn thư mục chứa helmet/nohelmet
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === 1️⃣ Tiền xử lý ảnh ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),      # ResNet input size
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# === 2️⃣ Nạp dữ liệu từ thư mục ===
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

# Tách train / val (80/20)
print(f"📁 Các class tìm thấy: {dataset.classes}")
print(f"🔢 Số lượng class: {len(dataset.classes)}")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# === 3️⃣ Dùng mô hình ResNet18 pretrained ===
# model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
# num_features = model.fc.in_features
# model.fc = nn.Linear(num_features, 2)  # 2 lớp: helmet, nohelmet
# model = model.to(DEVICE)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(dataset.classes))  
model = model.to(DEVICE)
# === 4️⃣ Hàm mất mát và tối ưu ===
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# === 5️⃣ Vòng huấn luyện ===
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # === Validation ===
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss/len(train_loader):.4f}, Val Acc: {acc:.2f}%")

# === 6️⃣ Lưu mô hình ===
torch.save(model.state_dict(), "helmet_classifier.pth")
print("✅ Huấn luyện xong! Mô hình lưu tại: helmet_classifier.pth")