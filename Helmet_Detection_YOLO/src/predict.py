from ultralytics import YOLO
import cv2

# Load model đã train xong (nằm trong runs/train/helmet_yolo_v26/weights/best.pt)
model = YOLO('runs/train/helmet_yolo_v26/weights/best.pt')

# Chạy trên webcam hoặc video
results = model.predict(source="0", show=True, conf=0.5) 

# Nếu muốn lưu kết quả video:
# model.predict(source="videos/test.mp4", save=True)