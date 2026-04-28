import json
import os
import cv2
import numpy as np

DATASET_ROOT = "../Seaclear Marine Debris Dataset"
ANNOTATIONS  = os.path.join(DATASET_ROOT, "dataset.json")

# Our cleanly split dataset
IMG_DIR = "dataset_preprocessed/images" 

# Output directories
MASK_DIR = "dataset_masks"
YOLO_SEG_DIR = "dataset_yolo_seg"
YAML_FILE = "seaclear_seg.yaml"

def run_segmentation():
    print("Loading annotations...")
    with open(ANNOTATIONS, 'r') as f:
        coco = json.load(f)

    # Category mapping
    cat_map = {}
    for c in coco['categories']:
        n = c['name'].lower()
        if 'plastic' in n: new_id = 0
        elif 'metal' in n: new_id = 1
        elif 'glass' in n: new_id = 2
        elif 'net' in n: new_id = 3
        else: new_id = 4
        cat_map[c['id']] = new_id

    # Map filename to annotations
    img_id_map = {img['file_name'].split('/')[-1]: img for img in coco['images']}
    ann_by_img_id = {}
    for ann in coco['annotations']:
        ann_by_img_id.setdefault(ann['image_id'], []).append(ann)

    splits = ['train', 'val', 'test']
    
    for split in splits:
        os.makedirs(os.path.join(MASK_DIR, split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_SEG_DIR, 'labels', split), exist_ok=True)
        # We don't need to copy images to yolo_seg, YOLO can read images from dataset_preprocessed directly 
        # if we set up the yaml right, but for standard structure we will use the YAML to point to dataset_preprocessed images.
        
        split_img_dir = os.path.join(IMG_DIR, split)
        if not os.path.exists(split_img_dir):
            continue
            
        files = os.listdir(split_img_dir)
        print(f"\nProcessing {split} split ({len(files)} files)...")
        
        for i, fname in enumerate(files):
            if i > 0 and i % 500 == 0:
                print(f"  Processed {i}/{len(files)} images...")
                
            if fname not in img_id_map:
                continue
                
            img_info = img_id_map[fname]
            img_id = img_info['id']
            W, H = img_info['width'], img_info['height']
            
            # 1. Create Physical Binary Mask
            # Initialize a pitch black image
            mask = np.zeros((H, W), dtype=np.uint8)
            
            # 2. Prepare YOLO Seg format lines
            label_lines = []
            
            if img_id in ann_by_img_id:
                for ann in ann_by_img_id[img_id]:
                    # Some annotations might not have segmentation or it might be empty
                    if 'segmentation' not in ann or not ann['segmentation']:
                        continue
                        
                    cls_id = cat_map[ann['category_id']]
                    
                    for poly in ann['segmentation']:
                        if len(poly) < 6: continue # needs at least 3 points (x,y)
                        
                        # Draw onto binary mask (fill with white)
                        pts = np.array(poly, np.int32).reshape((-1, 1, 2))
                        cv2.fillPoly(mask, [pts], 255)
                        
                        # Normalize for YOLO-Seg format
                        norm_poly = []
                        for j in range(0, len(poly), 2):
                            px = poly[j] / W
                            py = poly[j+1] / H
                            norm_poly.extend([f"{px:.6f}", f"{py:.6f}"])
                        
                        line = f"{cls_id} " + " ".join(norm_poly)
                        label_lines.append(line)
            
            # Save Binary Mask
            mask_path = os.path.join(MASK_DIR, split, fname)
            # Resize the mask to 640x640 to save space, otherwise saving 8000 4K masks takes forever
            mask_resized = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(mask_path, mask_resized)
            
            # Save YOLO Seg Labels
            label_path = os.path.join(YOLO_SEG_DIR, 'labels', split, fname.rsplit('.', 1)[0] + '.txt')
            with open(label_path, 'w') as lf:
                lf.write("\n".join(label_lines) + "\n")
                
            # Create a hardlink to the image so YOLO finds it without using extra disk space
            img_seg_dir = os.path.join(YOLO_SEG_DIR, 'images', split)
            os.makedirs(img_seg_dir, exist_ok=True)
            src_img = os.path.join(split_img_dir, fname)
            dst_img = os.path.join(img_seg_dir, fname)
            if not os.path.exists(dst_img):
                try:
                    os.link(src_img, dst_img)
                except OSError:
                    # Fallback to copy if hardlink fails (e.g., across drives)
                    import shutil
                    shutil.copy2(src_img, dst_img)

    # Generate YOLO Seg YAML
    yaml_content = f"""path: ./{YOLO_SEG_DIR}
train: images/train
val: images/val
test: images/test
nc: 5
names: ['plastic', 'metal', 'glass', 'net', 'other']
"""
    with open(YAML_FILE, 'w') as f:
        f.write(yaml_content)

    print("\nSegmentation Mask Generation Complete!")

if __name__ == '__main__':
    run_segmentation()
