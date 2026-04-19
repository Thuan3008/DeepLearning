import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
import os

# ==========================================
# 1. NẠP MÔ HÌNH (LOAD MODELS)
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("🔥 Đang nạp YOLO26 (Kẻ đi săn)...")
yolo_model = YOLO('yolo26n.pt')

print("⚖️ Đang nạp ResNet18 (Giám khảo)...")
resnet_model = models.resnet18(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 2)
resnet_model.load_state_dict(torch.load("helmet_classifier.pth", map_location=DEVICE))
resnet_model = resnet_model.to(DEVICE)
resnet_model.eval()

CLASSES = ['helmet', 'nohelmet']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# 2. CÁC HÀM TOÁN HỌC HỖ TRỢ
# ==========================================
def is_riding(person_box, moto_boxes):
    px1, py1, px2, py2 = person_box
    person_center_x = (px1 + px2) / 2
    person_center_y = (py1 + py2) / 2

    for mx1, my1, mx2, my2 in moto_boxes:
        if mx1 < person_center_x < mx2 and my1 < person_center_y < my2:
            return True
    return False

def crop_head(frame, person_box):
    x1, y1, x2, y2 = map(int, person_box)
    h = y2 - y1
    w = x2 - x1
    
    head_y2 = int(y1 + h * 0.25)
    head_x1 = int(x1 + w * 0.15)
    head_x2 = int(x2 - w * 0.15)
    
    cropped = frame[max(0, y1):max(0, head_y2), max(0, head_x1):max(0, head_x2)]
    return cropped, (head_x1, y1, head_x2, head_y2)

# ==========================================
# 3. CHUẨN BỊ THƯ MỤC LƯU THEO ĐƯỜNG DẪN CỦA ÔNG
# ==========================================
base_save_dir = r"E:\HocKi6\DeepLearning\captures"
with_helmet_dir = os.path.join(base_save_dir, "with_helmet")
without_helmet_dir = os.path.join(base_save_dir, "without_helmet")

# Tự động tạo nếu chưa có
os.makedirs(with_helmet_dir, exist_ok=True)
os.makedirs(without_helmet_dir, exist_ok=True)

frame_count = 0
SAVE_INTERVAL = 15 # Lưu mỗi nửa giây để chống rác ổ cứng

# ==========================================
# 4. CHẠY HỆ THỐNG TRÊN VIDEO
# ==========================================
video_path = r"E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\src\Video\Camera PTZ Trang Phục biểu diễn - Đã Chỉnh Sửa.mp4" 
cap = cv2.VideoCapture(video_path)

print("🚀 Hệ thống bắt đầu chạy... (Nhấn 'q' để thoát)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    
    # Clone một khung hình gốc (không có hình vẽ) để lưu ảnh cho đẹp
    clean_frame = frame.copy() 

    # Quét YOLO
    results = yolo_model.predict(frame, classes=[0, 3], conf=0.4, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()

    persons = boxes[classes == 0]
    motorcycles = boxes[classes == 3]

    for person_box in persons:
        if is_riding(person_box, motorcycles):
            
            head_img, head_coords = crop_head(frame, person_box)
            if head_img.size == 0: continue

            # ResNet chấm điểm
            head_rgb = cv2.cvtColor(head_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(head_rgb)
            input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs = resnet_model(input_tensor)
                _, predicted = torch.max(outputs, 1)
                label_name = CLASSES[predicted.item()]

            # Lấy toạ độ để vẽ và cắt
            px1, py1, px2, py2 = map(int, person_box)
            hx1, hy1, hx2, hy2 = head_coords
            
            # Phân loại thư mục lưu và vẽ khung
            if label_name == 'nohelmet':
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
                cv2.putText(frame, "NoHelmet", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                target_folder = without_helmet_dir
                prefix = "no_helmet"
            else:
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
                cv2.putText(frame, "Helmet", (hx1, hy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                target_folder = with_helmet_dir
                prefix = "with_helmet"

            # === LƯU ẢNH "CẢ NGƯỜI" VÀO ĐÚNG FOLDER ===
            if frame_count % SAVE_INTERVAL == 0:
                # Cắt toàn bộ người từ ảnh GỐC (chưa bị vẽ đè lên) để có bức ảnh sạch sẽ nhất
                person_crop = clean_frame[max(0, py1):max(0, py2), max(0, px1):max(0, px2)]
                
                if person_crop.size > 0:
                    filename = f"{prefix}_{frame_count}_{px1}.jpg"
                    save_path = os.path.join(target_folder, filename)
                    cv2.imwrite(save_path, person_crop)
                    print(f"📁 Đã phân loại vào {target_folder.split(os.sep)[-1]}: {filename}")

    # Hiển thị
    cv2.imshow("He Thong Phat Nguoi AI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Hoàn tất! Ảnh đã được lưu tại: {base_save_dir}")