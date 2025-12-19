from ultralytics import YOLO
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')
    model.train(data='data.yaml', epochs=100, imgsz=1216, batch=2, workers=0)