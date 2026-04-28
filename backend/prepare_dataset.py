import json
import os
import shutil
import random

DATASET_ROOT = "../Seaclear Marine Debris Dataset"
ANNOTATIONS  = os.path.join(DATASET_ROOT, "dataset.json")
OUTPUT_DIR   = "dataset_yolo"
YAML_FILE    = "seaclear.yaml"

def build_file_map():
    file_map = {}
    for root, _, files in os.walk(DATASET_ROOT):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_map[f] = os.path.join(root, f)
    return file_map

def prepare_dataset():
    print("Reading annotations...")
    with open(ANNOTATIONS, 'r') as f:
        coco = json.load(f)

    # Category mapping (based on previous logic)
    cat_map = {}
    for c in coco['categories']:
        n = c['name'].lower()
        if 'plastic' in n: new_id = 0
        elif 'metal' in n: new_id = 1
        elif 'glass' in n: new_id = 2
        elif 'net' in n: new_id = 3
        else: new_id = 4
        cat_map[c['id']] = new_id

    # Clean old directory
    if os.path.exists(OUTPUT_DIR):
        print(f"Cleaning existing {OUTPUT_DIR} directory...")
        shutil.rmtree(OUTPUT_DIR)

    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    img_map = {img['id']: img for img in coco['images']}
    ann_by_img = {}
    for ann in coco['annotations']:
        ann_by_img.setdefault(ann['image_id'], []).append(ann)

    file_map = build_file_map()
    print(f"Found {len(file_map)} total image files on disk.")

    # Get valid images (images that exist on disk and have annotations)
    valid_images = []
    for img_id, img_info in img_map.items():
        if img_id not in ann_by_img: continue
        fname = img_info['file_name'].split('/')[-1]
        src = file_map.get(fname)
        if src and os.path.exists(src):
            valid_images.append({
                'img_id': img_id,
                'img_info': img_info,
                'src': src,
                'fname': fname
            })
            
    print(f"Found {len(valid_images)} valid images with annotations.")
    
    # Shuffle the dataset randomly
    print("Shuffling dataset...")
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(valid_images)
    
    total = len(valid_images)
    train_count = int(0.7 * total)
    val_count = int(0.2 * total)
    
    # Process and copy files
    print("Splitting dataset and converting to YOLO format...")
    counts = {'train': 0, 'val': 0, 'test': 0}
    
    for i, item in enumerate(valid_images):
        if i < train_count:
            split = 'train'
        elif i < train_count + val_count:
            split = 'val'
        else:
            split = 'test'
            
        counts[split] += 1
        
        src = item['src']
        fname = item['fname']
        img_info = item['img_info']
        img_id = item['img_id']
        
        # Copy image
        dst_img = os.path.join(OUTPUT_DIR, 'images', split, fname)
        shutil.copy2(src, dst_img)
        
        # Write labels
        W, H = img_info['width'], img_info['height']
        label_file = os.path.join(OUTPUT_DIR, 'labels', split, fname.rsplit('.', 1)[0] + '.txt')
        
        with open(label_file, 'w') as lf:
            for ann in ann_by_img[img_id]:
                x, y, w, h = ann['bbox']
                cx = (x + w / 2) / W
                cy = (y + h / 2) / H
                nw = w / W
                nh = h / H
                cls = cat_map[ann['category_id']]
                lf.write(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

    # Generate YAML
    yaml_content = f"""path: ./{OUTPUT_DIR}
train: images/train
val: images/val
test: images/test
nc: 5
names: ['plastic', 'metal', 'glass', 'net', 'other']
"""
    with open(YAML_FILE, "w") as f:
        f.write(yaml_content)

    print("\nDataset preparation complete!")
    print("=" * 30)
    print(f"Train: {counts['train']} images")
    print(f"Val:   {counts['val']} images")
    print(f"Test:  {counts['test']} images")
    print("=" * 30)
    print(f"YAML file saved to {YAML_FILE}")

if __name__ == '__main__':
    prepare_dataset()
