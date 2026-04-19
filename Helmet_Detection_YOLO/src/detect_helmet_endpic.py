import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
import os

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THIẾT BỊ
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Đường dẫn ảnh đầu vào
INPUT_IMAGE = r"E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\src\Video\scc.png"
# Thư mục lưu kết quả
BASE_SAVE_DIR = r"E:\HocKi6\DeepLearning\captures"

with_helmet_dir = os.path.join(BASE_SAVE_DIR, "with_helmet")
without_helmet_dir = os.path.join(BASE_SAVE_DIR, "without_helmet")
os.makedirs(with_helmet_dir, exist_ok=True)
os.makedirs(without_helmet_dir, exist_ok=True)

# ==========================================
# 2. NẠP MÔ HÌNH
# ==========================================
print("🔥 Đang nạp YOLO và ResNet18...")
yolo_model = YOLO('yolov8n.pt')

resnet_model = models.resnet18(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 2)
resnet_model.load_state_dict(torch.load("helmet_classifier.pth", map_location=DEVICE))
resnet_model = resnet_model.to(DEVICE).eval()

CLASSES = ['helmet', 'nohelmet']
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# 3. HÀM HỖ TRỢ
# ==========================================
def is_riding(person_box, moto_boxes):
    px1, py1, px2, py2 = person_box
    pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
    for mx1, my1, mx2, my2 in moto_boxes:
        if mx1 < pcx < mx2 and my1 < pcy < my2: return True
    return False

def crop_head(frame, person_box):
    x1, y1, x2, y2 = map(int, person_box)
    h, w = y2 - y1, x2 - x1
    head_y2, head_x1, head_x2 = int(y1 + h * 0.25), int(x1 + w * 0.15), int(x2 - w * 0.15)
    return frame[max(0, y1):max(0, head_y2), max(0, head_x1):max(0, head_x2)], (head_x1, y1, head_x2, head_y2)

# ==========================================
# 4. THỰC THI
# ==========================================
frame = cv2.imread(INPUT_IMAGE)
if frame is None:
    print("❌ Không tìm thấy ảnh!")
    exit()

clean_frame = frame.copy()
results = yolo_model.predict(frame, classes=[0, 3], conf=0.4, verbose=False)
boxes, clss = results[0].boxes.xyxy.cpu().numpy(), results[0].boxes.cls.cpu().numpy()

persons = boxes[clss == 0]
motorcycles = boxes[clss == 3]

print(f"🔎 Phát hiện {len(persons)} người và {len(motorcycles)} xe máy.")

for i, p_box in enumerate(persons):
    if is_riding(p_box, motorcycles):
        head_img, head_coords = crop_head(frame, p_box)
        if head_img.size == 0: continue

        # Phân loại bằng ResNet
        img_rgb = cv2.cvtColor(head_img, cv2.COLOR_BGR2RGB)
        input_tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = resnet_model(input_tensor)
            _, predicted = torch.max(outputs, 1)
            label = CLASSES[predicted.item()]

        px1, py1, px2, py2 = map(int, p_box)
        
        # Lưu và vẽ
        if label == 'nohelmet':
            folder, prefix, color = without_helmet_dir, "no_helmet", (0, 0, 255)
            cv2.putText(frame, "NoHelmet", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            folder, prefix, color = with_helmet_dir, "with_helmet", (0, 255, 0)
            cv2.putText(frame, "Helmet", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        
        # Lưu ảnh cắt "cả người"
        person_crop = clean_frame[max(0, py1):max(0, py2), max(0, px1):max(0, px2)]
        save_path = os.path.join(folder, f"{prefix}_result_{i}.jpg")
        cv2.imwrite(save_path, person_crop)
        print(f"✅ Đã lưu: {save_path}")

# Hiển thị kết quả tổng quan
cv2.imshow("Result", frame)
cv2.imwrite("final_detection_result.jpg", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()