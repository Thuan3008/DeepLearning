from ultralytics import YOLO

def train_model():
    # Load model
    model = YOLO('models/yolo26s.pt') 

    # Huấn luyện
    model.train(
        data='helmet_data.yaml',
        epochs=100,
        imgsz=640,
        batch=8,       
        device=0,      # Chạy GPU
        workers=2,     # Số worker để tải dữ liệu
        name='helmet_yolo_v26'
    )

if __name__ == '__main__':
    train_model()