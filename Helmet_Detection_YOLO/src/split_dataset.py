import os, shutil, random

root = r"E:\HocKi6\DeepLearning\Helmet_Detection_YOLO\data"
images_dir = os.path.join(root, "images")
labels_dir = os.path.join(root, "labels_auto")

# Tạo thư mục YOLO style
for split in ["train", "val"]:
    os.makedirs(os.path.join(root, "images", split), exist_ok=True)
    os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

# Chia 80% train, 20% val
for cls_name in ["helmet", "nohelmet"]:
    img_folder = os.path.join(images_dir, cls_name)
    img_files = [f for f in os.listdir(img_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    random.shuffle(img_files)

    split_idx = int(0.8 * len(img_files))
    train_files = img_files[:split_idx]
    val_files = img_files[split_idx:]

    for split, files in [("train", train_files), ("val", val_files)]:
        for name in files:
            img_src = os.path.join(img_folder, name)
            lbl_src = os.path.join(labels_dir, name.rsplit('.', 1)[0] + ".txt")

            if os.path.exists(lbl_src):
                shutil.copy(img_src, os.path.join(root, "images", split, name))
                shutil.copy(lbl_src, os.path.join(root, "labels", split, name.rsplit('.', 1)[0] + ".txt"))

print("✅ Đã chia dữ liệu thành train/val và tạo cấu trúc YOLO chuẩn.")
