import os
import cv2
import shutil
from pathlib import Path
import numpy as np

SRC_DIR = "dataset_yolo"
DST_DIR = "dataset_preprocessed"

def preprocess_image(img_path, dst_path):
    # Read the image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read {img_path}")
        return

    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Apply Median filter (remove noise)
    median = cv2.medianBlur(gray, 5)

    # 3. Histogram equalization (improve contrast)
    equalized = cv2.equalizeHist(median)

    # 4. Contrast stretching
    stretched = cv2.normalize(equalized, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # 5. Gamma correction
    gamma = 1.5
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gamma_corrected = cv2.LUT(stretched, table)

    # 6. Convert back to 3-channel image
    final_img = cv2.cvtColor(gamma_corrected, cv2.COLOR_GRAY2BGR)

    # Save the preprocessed image
    cv2.imwrite(dst_path, final_img)

def process_dataset():
    if not os.path.exists(SRC_DIR):
        print(f"Error: {SRC_DIR} not found. Please run prepare_dataset.py first.")
        return

    if os.path.exists(DST_DIR):
        print(f"Cleaning existing {DST_DIR} directory...")
        shutil.rmtree(DST_DIR)
        
    print(f"Creating {DST_DIR} structure...")
    os.makedirs(DST_DIR, exist_ok=True)
    
    # Copy labels directly
    src_labels = os.path.join(SRC_DIR, "labels")
    dst_labels = os.path.join(DST_DIR, "labels")
    if os.path.exists(src_labels):
        print("Copying labels...")
        shutil.copytree(src_labels, dst_labels)

    # Process images
    src_images = os.path.join(SRC_DIR, "images")
    dst_images = os.path.join(DST_DIR, "images")
    
    splits = ["train", "val", "test"]
    for split in splits:
        src_split = os.path.join(src_images, split)
        dst_split = os.path.join(dst_images, split)
        
        if not os.path.exists(src_split):
            continue
            
        os.makedirs(dst_split, exist_ok=True)
        files = os.listdir(src_split)
        total = len(files)
        
        print(f"\nProcessing {split} split ({total} images)...")
        for i, fname in enumerate(files):
            if i > 0 and i % 500 == 0:
                print(f"  Processed {i}/{total} images...")
                
            src_path = os.path.join(src_split, fname)
            dst_path = os.path.join(dst_split, fname)
            preprocess_image(src_path, dst_path)

    print("\nDataset preprocessing complete!")

if __name__ == '__main__':
    process_dataset()
