# ============================================================
# File: detect_helmet_video_confidence.py
# Mô tả: Phát hiện người đội / không đội mũ bảo hiểm từ video
#        ⚡ Đã tích hợp hàm tự động CẮT VÙNG ĐẦU (Heuristic Crop)
# ============================================================

from ultralytics import YOLO
import cv2
import os

def crop_head_only(frame, box, expand_ratio=0.1):
    """
    Hàm tính toán tọa độ để chỉ lấy phần đầu từ khung hình toàn thân.
    """
    x1, y1, x2, y2 = map(int, box)
    w = x2 - x1
    h = y2 - y1

    # 1. Tính toán vùng đầu (Chỉ lấy 25% phía trên cùng)
    head_y1 = y1
    head_y2 = int(y1 + h * 0.25) 

    # 2. Bóp chiều rộng lại (Bỏ 25% bên trái, 25% bên phải)
    head_x1 = int(x1 + w * 0.25)
    head_x2 = int(x2 - w * 0.25)

    # 3. Mở rộng một xíu để không bị lẹm mất mép mũ
    expand_w = int((head_x2 - head_x1) * expand_ratio)
    expand_h = int((head_y2 - head_y1) * expand_ratio)
    
    head_x1 = max(0, head_x1 - expand_w)
    head_y1 = max(0, head_y1 - expand_h)
    head_x2 = min(frame.shape[1], head_x2 + expand_w)
    head_y2 = min(frame.shape[0], head_y2 + expand_h)

    return head_x1, head_y1, head_x2, head_y2
    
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
save_interval = 10       # Lưu mỗi 10 frame (Giúp không bị spam ảnh)
CONF_THRESHOLD = 0.6     # Ngưỡng confidence

# =====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Dự đoán trên từng khung hình
    results = model.predict(source=frame, conf=0.5, verbose=False)
    annotated_frame = results[0].plot()  # Ảnh gốc có vẽ khung to của YOLO

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
            confidence = float(conf)
            if confidence < CONF_THRESHOLD:
                continue

            cls_id = int(cls_id)

            # === ⚙️ Cắt chỉ lấy phần đầu (Thay vì mở rộng cả xe) ===
            head_x1, head_y1, head_x2, head_y2 = crop_head_only(frame, box, expand_ratio=0.1)

            # Cắt vùng ảnh phần đầu để lưu
            cropped = frame[head_y1:head_y2, head_x1:head_x2]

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

            # (Tùy chọn) Vẽ thêm khung màu xanh lá quanh ĐẦU trên video để dễ theo dõi
            cv2.rectangle(annotated_frame, (head_x1, head_y1), (head_x2, head_y2), (0, 255, 0), 2)

            # === Chỉ lưu ảnh nếu đến chu kỳ (giảm thiểu rác ổ cứng) ===
            if frame_count % save_interval == 0:
                # === Tạo tên file duy nhất ===
                filename = f"{label_name}_{confidence:.2f}_{frame_count}_{head_x1}_{head_y1}.jpg"
                save_path = os.path.join(label_dir, filename)

                # === Lưu ảnh ===
                if not os.path.exists(save_path):
                    cv2.imwrite(save_path, cropped)
                    print(f"💾 Lưu phần đầu {label_name} ({confidence*100:.1f}%): {save_path}")

    # === Hiển thị video ===
    cv2.imshow("🪖 Helmet Detection (Conf > 60%)", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Xử lý video hoàn tất!")
print("📸 Ảnh ĐẦU NGƯỜI được lưu trong thư mục:")
print("    captures/with_helmet/")
print("    captures/without_helmet/")