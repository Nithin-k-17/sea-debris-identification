import os
import cv2
import numpy as np
import csv

IMG_DIR = "dataset_preprocessed/images"
MASK_DIR = "dataset_masks"
OUTPUT_CSV = "debris_features.csv"

def extract_features():
    print(f"Starting feature extraction. Output will be saved to {OUTPUT_CSV}")
    
    # Open CSV file for writing
    with open(OUTPUT_CSV, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write header
        writer.writerow(['Filename', 'Split', 'Debris_ID', 'Area', 'Perimeter', 'Aspect_Ratio', 'Circularity', 'Mean_Intensity'])
        
        splits = ['train', 'val', 'test']
        
        for split in splits:
            img_split_dir = os.path.join(IMG_DIR, split)
            mask_split_dir = os.path.join(MASK_DIR, split)
            
            if not os.path.exists(img_split_dir) or not os.path.exists(mask_split_dir):
                continue
                
            files = os.listdir(img_split_dir)
            total = len(files)
            print(f"\nProcessing {split} split ({total} images)...")
            
            for i, fname in enumerate(files):
                if i > 0 and i % 500 == 0:
                    print(f"  Processed {i}/{total} images...")
                    
                img_path = os.path.join(img_split_dir, fname)
                mask_path = os.path.join(mask_split_dir, fname)
                
                if not os.path.exists(mask_path):
                    continue
                    
                # Read image in grayscale to calculate mean intensity
                img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                # Read mask in grayscale (should already be binary, but just in case)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                
                if img_gray is None or mask is None:
                    continue
                    
                # Resize image to match mask if they differ (masks were resized to 640x640)
                if img_gray.shape != mask.shape:
                    img_gray = cv2.resize(img_gray, (mask.shape[1], mask.shape[0]))
                    
                # Threshold mask to ensure it's strictly binary
                _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                
                # Find contours
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for debris_id, contour in enumerate(contours):
                    area = cv2.contourArea(contour)
                    
                    # Ignore extremely small noise
                    if area < 10:
                        continue
                        
                    perimeter = cv2.arcLength(contour, True)
                    
                    # Aspect Ratio
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = float(w) / h if h > 0 else 0
                    
                    # Circularity = 4 * pi * Area / Perimeter^2
                    # (1.0 means perfectly circular)
                    if perimeter == 0:
                        circularity = 0
                    else:
                        circularity = (4 * np.pi * area) / (perimeter ** 2)
                        
                    # Mean Intensity
                    # Create a blank mask for just this single contour to find its specific intensity
                    single_mask = np.zeros_like(binary_mask)
                    cv2.drawContours(single_mask, [contour], -1, 255, thickness=cv2.FILLED)
                    
                    mean_val = cv2.mean(img_gray, mask=single_mask)
                    mean_intensity = mean_val[0]
                    
                    # Write row
                    writer.writerow([
                        fname,
                        split,
                        debris_id,
                        f"{area:.2f}",
                        f"{perimeter:.2f}",
                        f"{aspect_ratio:.2f}",
                        f"{circularity:.4f}",
                        f"{mean_intensity:.2f}"
                    ])

    print("\nFeature extraction complete!")

if __name__ == '__main__':
    extract_features()
