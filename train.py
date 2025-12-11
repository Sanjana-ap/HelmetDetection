from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt')
    model.train(
        data='data.yaml',
        epochs=100,        # Increase for better accuracy
        imgsz=640,
        batch=8,           # 4GB GPU → safe batch size
        workers=0,         # Required for Windows
        device=0,          # Use GPU
        name='helmet_train'
    )

if __name__ == "__main__":
    main()
