from ultralytics import YOLO
import cv2

# Nạp mô hình đã huấn luyện
model = YOLO("E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\runs\\detect\\helmet_yolo_v26\\weights\\best.pt")

# Ảnh cần kiểm tra
image_path = "E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\src\\Video\\OIP.jpg"

# Dự đoán (tắt show tự động để mình tự hiển thị)
results = model.predict(source=image_path, conf=0.5, show=False)

# Lấy ảnh kết quả (đã vẽ khung)
result_img = results[0].plot()

# Hiển thị ảnh cho đến khi bấm 'Q'
cv2.imshow("Detection Result", result_img)
print("👉 Nhấn phím Q để thoát...")
while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

# Lưu ảnh
cv2.imwrite("result.jpg", result_img)
print("✅ Kết quả đã lưu tại result.jpg")
