# ============================================================
# 🧠 train_helmet_yolo.py
# Huấn luyện YOLOv8 để phát hiện người đội / không đội mũ bảo hiểm
# ============================================================

from ultralytics import YOLO
import os

# === 🗂️ Cấu hình đường dẫn dataset ===
# 👉 Thay đường dẫn này bằng nơi bạn lưu file helmet_data.yaml
data_yaml = r"E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\helmet_data.yaml"

# === ⚙️ Các thông số huấn luyện ===
model_name = "yolov26s.pt"   # mô hình nhỏ, huấn luyện nhanh
epochs = 50                 # số lần lặp huấn luyện
imgsz = 640                 # kích thước ảnh đầu vào
project_name = "runs/train" # thư mục lưu kết quả
exp_name = "helmet_yolo"    # tên subfolder kết quả

# === 🚀 Huấn luyện YOLO ===
def train_yolo():
    print("🚀 Bắt đầu huấn luyện YOLO26...")
    model = YOLO(model_name)

    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        project=project_name,
        name=exp_name,
        exist_ok=True  # không tạo thư mục exp2, exp3
    )

    print("\n✅ Huấn luyện hoàn tất!")
    print(f"📁 Kết quả lưu tại: {os.path.join(project_name, exp_name)}")
    print(f"📦 File mô hình tốt nhất: {os.path.join(project_name, exp_name, 'weights', 'best.pt')}")

if __name__ == "__main__":
    train_yolo()
