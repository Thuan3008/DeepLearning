from ultralytics import YOLO
import os
from PIL import Image

# === Đường dẫn dataset ===
root_dir = r"E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\data\images"
output_dir = os.path.join(root_dir, "labels_auto")
os.makedirs(output_dir, exist_ok=True)

# === Load model YOLO pretrained (detect người) ===
model = YOLO("yolo26n.pt")

# === Gán class ID cho từng thư mục ===
classes = {"helmet": 0, "nohelmet": 1}

for cls_name, cls_id in classes.items():
    folder = os.path.join(root_dir, cls_name)
    if not os.path.exists(folder):
        print(f"⚠️ Thư mục {folder} không tồn tại, bỏ qua.")
        continue

    for img_name in os.listdir(folder):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(folder, img_name)

        # ✅ Kiểm tra ảnh có đọc được không
        try:
            with Image.open(img_path) as img:
                img.verify()  # kiểm tra hợp lệ
        except Exception as e:
            print(f"❌ Ảnh bị lỗi, bỏ qua: {img_name} ({e})")
            continue

        try:
            results = model(img_path, verbose=False)[0]
        except Exception as e:
            print(f"⚠️ Lỗi khi YOLO đọc ảnh {img_name}: {e}")
            continue

        # === Nếu không phát hiện người nào ===
        if not hasattr(results, "boxes") or results.boxes is None or len(results.boxes) == 0:
            print(f"⚠️ Không phát hiện người trong: {img_name} → Gán box toàn ảnh.")
            label_path = os.path.join(output_dir, img_name.rsplit('.', 1)[0] + ".txt")
            with open(label_path, "w") as f:
                f.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")
            continue

        # === Nếu phát hiện được người ===
        label_path = os.path.join(output_dir, img_name.rsplit('.', 1)[0] + ".txt")
        with open(label_path, "w") as f:
            for box in results.boxes:
                try:
                    x_center, y_center, w, h = box.xywhn[0].tolist()
                    f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                except Exception as e:
                    print(f"⚠️ Bỏ qua box lỗi trong {img_name}: {e}")
                    continue

print("✅ Hoàn tất sinh nhãn .txt tự động cho tất cả ảnh (bỏ qua ảnh lỗi).")
