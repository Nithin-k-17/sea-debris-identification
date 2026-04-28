import os
import shutil
from ultralytics import YOLO

YAML_FILE = "seaclear_seg.yaml"

def train():
    print(f"Loading dataset configuration from {YAML_FILE}...")
    
    # We use the segmentation model (nano version for speed)
    model = YOLO('yolov8n-seg.pt')
    
    # Run initially for 3 epochs to fit within the time constraint on CPU
    epochs = 3
    
    print(f"Starting instance segmentation training for {epochs} epochs...")
    model.train(
        data=YAML_FILE,
        epochs=epochs,
        imgsz=320, # Reduced image size for 4x speedup
        batch=16,
        project='model',
        name='debris_detector_seg',
        exist_ok=True
    )
    print("Training complete! Copying best.pt into backend/model/best_seg.pt")
    
    # After training, copy best.pt to backend model folder
    best_pt = os.path.join("model", "debris_detector_seg", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs("model", exist_ok=True)
        shutil.copy2(best_pt, os.path.join("model", "best_seg.pt"))
        print("Model successfully copied!")
    else:
        print(f"Warning: {best_pt} not found. Training may have failed.")

if __name__ == '__main__':
    train()
