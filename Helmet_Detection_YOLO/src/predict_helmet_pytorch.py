import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision.ops import nms

# === 1️⃣ Kiểm tra thiết bị (CPU / GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Sử dụng thiết bị: {device}")

# === 2️⃣ Nạp mô hình YOLO (dạng PyTorch)
model = YOLO("E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\runs\\detect\\helmet_yolo_v26\\weights\\best.pt")
model.to(device)

# === 3️⃣ Đọc ảnh đầu vào
image_path = "E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\src\\Video\\hoc-sinh-khong-doi-mu-bao-hiem-5-1326.jpg"
img = cv2.imread(image_path)
orig_h, orig_w = img.shape[:2]

# === 4️⃣ Resize ảnh về 640x640 (chuẩn YOLO)
img_resized = cv2.resize(img, (640, 640))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

# === 5️⃣ Chuyển ảnh sang tensor (PyTorch)
img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
img_tensor = img_tensor.unsqueeze(0).to(device)

# === 6️⃣ Dự đoán bằng PyTorch
with torch.no_grad():
    results = model(img_tensor)

# === 7️⃣ Lấy kết quả (toạ độ, xác suất, class)
boxes = results[0].boxes.xyxy.cpu()
scores = results[0].boxes.conf.cpu()
labels = results[0].boxes.cls.cpu().int()

# === 8️⃣ Áp dụng Non-Maximum Suppression (PyTorch)
keep = nms(boxes, scores, iou_threshold=0.5)
boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

# === 9️⃣ Chuyển lại tỷ lệ khung về kích thước gốc
scale_x = orig_w / 640
scale_y = orig_h / 640
boxes[:, [0, 2]] *= scale_x
boxes[:, [1, 3]] *= scale_y

# === 🔟 Vẽ bounding box lên ảnh gốc
for box, score, label in zip(boxes, scores, labels):
    x1, y1, x2, y2 = map(int, box)
    cls_name = model.names[int(label)]
    color = (0, 255, 0) if cls_name == "helmet" else (0, 0, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, f"{cls_name} {score:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# === 11️⃣ Hiển thị kết quả
cv2.imshow("Helmet Detection (PyTorch)", img)
print("👉 Nhấn phím Q để thoát...")
while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cv2.destroyAllWindows()

# === 12️⃣ Lưu ảnh kết quả
cv2.imwrite("result_pytorch.jpg", img)
print("✅ Kết quả đã lưu tại result_pytorch.jpg")
