from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import os
from ultralytics import YOLO
from preprocess import run_all_steps

import os

def preprocess_for_inference(img):
    # Match the exact preprocessing done in preprocess_dataset.py
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    median = cv2.medianBlur(gray, 5)
    equalized = cv2.equalizeHist(median)
    stretched = cv2.normalize(equalized, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    gamma = 1.5
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gamma_corrected = cv2.LUT(stretched, table)
    final_img = cv2.cvtColor(gamma_corrected, cv2.COLOR_GRAY2BGR)
    return final_img

base_dir = os.path.dirname(os.path.abspath(__file__))
frontend_dir = os.path.join(base_dir, '..', 'frontend')

app = Flask(__name__, static_folder=frontend_dir, static_url_path='/')
CORS(app)

def img_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    npimg = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Could not read image"}), 400

    # Run all preprocessing steps
    steps = run_all_steps(img)

    # Try detection if model exists
    detected_image = None
    detected_labels = []
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_seg_path = os.path.join(base_dir, "model", "best_seg.pt")
        model_det_path = os.path.join(base_dir, "model", "best.pt")
        
        # The user placed the new 50-epoch model in best.pt, so prioritize it
        if os.path.exists(model_det_path):
            print("🚀 SUCCESS: Loading the new 50-epoch model from best.pt!")
            model = YOLO(model_det_path)
            # Use 10% confidence to be slightly forgiving but still highly accurate
            inference_img = preprocess_for_inference(img)
            results = model(inference_img, conf=0.10, iou=0.45)
            print(f"✅ Prediction complete! Found {len(results[0].boxes)} objects.")
            
            # Plot boxes on the original image for better UI presentation
            detected_img = results[0].plot(img=img.copy())
            detected_image = img_to_base64(detected_img)
            detected_labels = [r['name'] for r in results[0].summary()]
        elif os.path.exists(model_seg_path):
            model = YOLO(model_seg_path)
            inference_img = preprocess_for_inference(img)
            results = model(inference_img, conf=0.25, iou=0.45)
            detected_img = results[0].plot(img=img.copy())
            detected_image = img_to_base64(detected_img)
            detected_labels = [r['name'] for r in results[0].summary()]
        else:
            detected_image = steps["6_sharpened"]["image"]
            detected_labels = ["Model not trained yet - run train.py or train_seg.py first"]
    except Exception as e:
        detected_image = steps["1_original"]["image"]
        detected_labels = [f"Detection error: {str(e)}"]

    return jsonify({
        "steps": steps,
        "detected": detected_image,
        "labels": detected_labels
    })

if __name__ == '__main__':
    print("Starting Sea Debris Detection Server...")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=False, port=5000)