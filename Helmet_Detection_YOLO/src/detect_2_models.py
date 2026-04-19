from ultralytics import YOLO
import cv2

# === 1. NẠP 2 MÔ HÌNH ===
# YOLO tự động tải từ mạng về ở lần chạy đầu tiên, cực nhẹ!
model_xe = YOLO('yolo26n.pt') 
model_mu = YOLO('E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\runs\\detect\\helmet_yolo_v26\\weights\\best.pt') # 

# === 2. HÀM KIỂM TRA ĐẦU CÓ NẰM TRÊN XE KHÔNG ===
def is_inside(head_box, moto_box):
    # Lấy tọa độ
    hx1, hy1, hx2, hy2 = head_box
    mx1, my1, mx2, my2 = moto_box
    
    # Tính tâm của cái đầu
    head_center_x = (hx1 + hx2) / 2
    head_center_y = (hy1 + hy2) / 2
    
    # Kiểm tra tâm đầu có nằm lọt thỏm trong khung xe máy không
    # (Thường người ngồi trên xe thì đầu nằm ở nửa trên của xe, nên check thêm y)
    if (mx1 < head_center_x < mx2) and (my1 < head_center_y < my2):
        return True
    return False

# === 3. XỬ LÝ ẢNH ===
img_path = "E:\\HocKi6\\DeepLearning\\Helmet_Detection_YOLO\\src\\Video\\scc.png" # Thay bằng ảnh ông muốn test
frame = cv2.imread(img_path)

# Bước A: Tìm xe máy (classes=[3] nghĩa là chỉ tìm motorcycle)
results_xe = model_xe.predict(frame, classes=[3], conf=0.5, verbose=False)
boxes_xe = results_xe[0].boxes.xyxy.cpu().numpy() # Lấy danh sách tọa độ các xe máy

# Bước B: Tìm đầu / mũ
results_mu = model_mu.predict(frame, conf=0.5, verbose=False)

# Bước C: Ghép nối và Bắt lỗi
if len(results_mu[0].boxes) > 0:
    for box_mu, cls_mu, conf_mu in zip(results_mu[0].boxes.xyxy, results_mu[0].boxes.cls, results_mu[0].boxes.conf):
        
        box_mu = box_mu.cpu().numpy()
        cls_id = int(cls_mu)
        label = "With Helmet" if cls_id == 0 else "Without Helmet"
        
        # Kiểm tra xem cái đầu này có nằm trên chiếc xe máy nào không
        ngoi_tren_xe = False
        for box_x in boxes_xe:
            if is_inside(box_mu, box_x):
                ngoi_tren_xe = True
                break # Tìm thấy xe rồi thì dừng vòng lặp xe
        
        # CHỈ KHOANH VÙNG NẾU NGỒI TRÊN XE MÁY VÀ KHÔNG ĐỘI MŨ
        if ngoi_tren_xe and cls_id == 1:
            x1, y1, x2, y2 = map(int, box_mu)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"No Helmet: {conf_mu:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        elif ngoi_tren_xe and cls_id == 0:
            x1, y1, x2, y2 = map(int, box_mu)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Helmet: {conf_mu:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

# Hiển thị
cv2.imshow("He Thong Phat Nguoi", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()