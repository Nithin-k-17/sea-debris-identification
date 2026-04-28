import os
import shutil
from ultralytics import YOLO

YAML_FILE = "seaclear.yaml"

def train():
    print(f"Loading dataset configuration from {YAML_FILE}...")
    
    # Optional: We can change the model size here if needed (e.g. yolov8s.pt)
    model = YOLO('yolov8n.pt')
    
    print("Starting training...")
    model.train(
        data=YAML_FILE,
        epochs=50,
        imgsz=640,
        batch=16,
        project='model',
        name='debris_detector',
        exist_ok=True
    )
    print("Training complete! Copying best.pt into backend/model/best.pt")
    
    # After training, copy best.pt to backend model folder
    best_pt = os.path.join("model", "debris_detector", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs("model", exist_ok=True)
        shutil.copy2(best_pt, os.path.join("model", "best.pt"))

if __name__ == '__main__':
    train()