# ============================================================
# File: detect_helmet_video_confidence.py
# Mô tả: Phát hiện người đội / không đội mũ bảo hiểm từ video
#        và chỉ lưu ảnh có độ tin cậy (confidence) > 60%
#        ⚡ Bản mở rộng khung ảnh để thấy cả người + xe máy
# ============================================================

from ultralytics import YOLO
import cv2
import os

# === 1️⃣ Nạp mô hình đã huấn luyện ===
model = YOLO("E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\runs\\detect\\helmet_yolo_v26\\weights\\best.pt")

# === 2️⃣ Đường dẫn video đầu vào ===
video_path = "E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\src\\Video\\Camera PTZ Trang Phục biểu diễn - Đã Chỉnh Sửa.mp4"
# === 3️⃣ Tạo thư mục lưu ảnh ===
save_dir = "captures"
os.makedirs(os.path.join(save_dir, "with_helmet"), exist_ok=True)
os.makedirs(os.path.join(save_dir, "without_helmet"), exist_ok=True)

# === 4️⃣ Mở video ===
cap = cv2.VideoCapture(video_path)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("result_video.mp4", fourcc, fps, (width, height))

print("🎥 Đang xử lý video... Nhấn 'Q' để dừng.")

# === 5️⃣ Cấu hình ===
frame_count = 0
save_interval = 10       # Lưu mỗi 10 frame
CONF_THRESHOLD = 0.6     # Ngưỡng confidence
EXPAND_RATIO = 3.5       # ⚡ Mở rộng thêm 80% vùng quanh khung phát hiện

# =====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Dự đoán trên từng khung hình
    results = model.predict(source=frame, conf=0.5, verbose=False)
    annotated_frame = results[0].plot()  # Ảnh có khung vẽ

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
            confidence = float(conf)
            if confidence < CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box)
            cls_id = int(cls_id)

            # === ⚙️ Mở rộng khung ảnh (để thấy cả xe) ===
            w = x2 - x1
            h = y2 - y1
            expand_w = int(w * EXPAND_RATIO)
            expand_h = int(h * EXPAND_RATIO)

            # Cập nhật toạ độ mở rộng, giữ trong khung hình
            x1 = max(0, x1 - expand_w // 2)
            y1 = max(0, y1 - expand_h // 2)
            x2 = min(frame.shape[1], x2 + expand_w // 2)
            y2 = min(frame.shape[0], y2 + expand_h // 2)

            # Cắt vùng ảnh mở rộng
            cropped = frame[y1:y2, x1:x2]

            if cropped.size == 0:
                continue  # tránh lỗi ảnh trống

            # === Xác định thư mục lưu ===
            if cls_id == 0:
                label_dir = os.path.join(save_dir, "with_helmet")
                label_name = "with_helmet"
            elif cls_id == 1:
                label_dir = os.path.join(save_dir, "without_helmet")
                label_name = "without_helmet"
            else:
                continue

            # === Tạo tên file duy nhất ===
            filename = f"{label_name}_{confidence:.2f}_{frame_count}_{x1}_{y1}.jpg"
            save_path = os.path.join(label_dir, filename)

            # === Lưu ảnh (nếu chưa tồn tại) ===
            if not os.path.exists(save_path):
                cv2.imwrite(save_path, cropped)
                print(f"💾 Lưu {label_name} ({confidence*100:.1f}%): {save_path}")
            else:
                print(f"⏭️ Bỏ qua (đã tồn tại): {save_path}")

    # === Hiển thị video ===
    cv2.imshow("🪖 Helmet Detection (Conf > 60%)", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Xử lý video hoàn tất!")
print("📸 Ảnh được lưu trong thư mục:")
print("    captures/with_helmet/")
print("    captures/without_helmet/")