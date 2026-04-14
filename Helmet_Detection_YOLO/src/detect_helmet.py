# ============================================================
# 🧠 detect_helmet.py
# Dự đoán người đội / không đội mũ bảo hiểm bằng YOLO26
# ============================================================

from ultralytics import YOLO
import os

# === 🧾 Cấu hình đường dẫn ===
# ⚠️ Nhớ chỉnh lại đường dẫn tới file best.pt cho đúng nhé
# model_path = r"E:\\DangHoc\\TTNT\\DACK\\Code\\Phat_Hien_Khong_Mu_Bao_Hiem\\Phan_Loai_Anh_Cai_Tien\\runs\\detect\\helmet_detection\\weights\\best.pt"
model_path = r"E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\runs\\detect\\helmet_yolo_v26\\weights\\best.pt"

# Thư mục chứa ảnh cần dự đoán (có thể là ảnh mới hoặc ảnh trong val)
source_dir = r"E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\src\\Video\\OIP.jpg"

# Thư mục lưu kết quả
output_dir = "runs/detect_helmet"
result_name = "result"   # YOLO sẽ tạo thư mục runs/detect_helmet/result/

# === 🚀 Load mô hình YOLO ===
print("🚀 Đang load mô hình YOLO...")
model = YOLO(model_path)

# === 📸 Dự đoán ===
print("🔍 Đang chạy dự đoán trên thư mục ảnh...")
results = model.predict(
    source=source_dir,
    project=output_dir,
    name=result_name,
    save=True,        # lưu ảnh kết quả có bounding box
    conf=0.4,         # ngưỡng độ tin cậy (confidence threshold)
    imgsz=640,        # kích thước ảnh đầu vào
    exist_ok=True     # không tạo thêm result2, result3,...
)

print("\n✅ Dự đoán hoàn tất!")
print(f"📂 Kết quả lưu tại: {os.path.join(output_dir, result_name)}")
print("🖼️ Mỗi ảnh có khung bao quanh với nhãn: 'helmet' hoặc 'nohelmet'")