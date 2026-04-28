# Sea Debris Identification System 🌊
**Digital Image Processing (DIP) & Deep Learning Project**

This project leverages Digital Image Processing techniques and Deep Learning (YOLOv8) to accurately identify and segment marine debris from the SeaClear dataset. The pipeline is designed specifically to fulfill standard academic DIP syllabus requirements.

---

## 🛠️ DIP Pipeline (Completed Stages)

### Stage 1: Image Acquisition & Preparation
* Parsed the original `dataset.json` COCO format annotations.
* Successfully extracted and mapped 8,610 valid underwater images.
* Randomly shuffled and split the dataset into structured directories:
  * **Train**: 70% (6,027 images)
  * **Validation**: 20% (1,722 images)
  * **Test**: 10% (861 images)

### Stage 2 & 3: Preprocessing and Enhancement
To combat the low-contrast, noisy, and color-distorted nature of underwater photography, the entire dataset was processed sequentially with the following techniques:
1. **Grayscale Conversion**: Stripped color channels to focus on luminance.
2. **Median Filtering (5x5)**: Removed salt-and-pepper noise and water particle artifacts while preserving sharp object edges.
3. **Histogram Equalization**: Improved global contrast.
4. **Contrast Stretching**: Normalized pixel intensities perfectly from 0 to 255.
5. **Gamma Correction ($\gamma = 1.5$)**: Applied a non-linear curve to brighten dark, muddy mid-tones without blowing out highlights.

### Stage 4: Segmentation
* **Binary Masks**: Parsed exact ground-truth polygon coordinates from the JSON and mathematically drew solid white regions on pitch-black backgrounds, producing perfect binary masks (`dataset_masks/`).
* **Instance Segmentation**: Converted masks into normalized YOLO-Seg labels (`dataset_yolo_seg/`), upgrading the model objective from simple Bounding Box detection to full Instance Segmentation.

### Stage 5: Feature Extraction
* Automatically processed all masks and original images to extract mathematical properties of the debris.
* **Extracted Features**: Area, Perimeter, Aspect Ratio, Circularity, and Mean Pixel Intensity.
* Saved all extracted features into a comprehensive `debris_features.csv` file for statistical analysis and project reporting.

---

## 🌐 Web Interface (UI)
The project includes a Flask + Vanilla HTML/JS frontend that visualizes the pipeline interactively.
* Drag-and-drop an image to view **9 simultaneous DIP preprocessing steps** (CLAHE, Canny, Sobel, Morphological operations, etc.).
* Interactive **Before & After Viewer** for Contrast Stretching and Gamma Correction.
* Live YOLO detection result viewer.

---

## 🚀 Completed: Classification / Detection Training
* **Stage 6**: Successfully trained the YOLOv8 Instance Segmentation model on our highly optimized and preprocessed dataset! The final trained model weights (`best.pt`) are integrated directly into the web application to provide accurate, real-time debris detection.
