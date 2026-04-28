import cv2
import numpy as np
import base64

def img_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

def load_image(path):
    return cv2.imread(path)

def color_correction(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    result = cv2.merge([l, a, b])
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

def clahe_equalization(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    result = cv2.merge([l, a, b])
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

def gaussian_denoise(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def median_denoise(img):
    return cv2.medianBlur(img, 5)

def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def canny_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Lower thresholds to pick up more edges in murky underwater images
    edges = cv2.Canny(gray, 30, 100)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def morphological_ops(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)

def sobel_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobelx, sobely)
    # Normalize to 0-255 to make the edges bright and visible
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
    sobel = np.uint8(sobel)
    return cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)

def histogram_data(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    return hist.flatten().tolist()

def contrast_stretching(img):
    return cv2.normalize(img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

def gamma_correction(img, gamma=1.5):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def run_all_steps(img):
    steps = {
        "1_original":        img,
        "2_color_corrected": color_correction(img),
        "3_clahe":           clahe_equalization(img),
        "4_gaussian_denoise":gaussian_denoise(img),
        "5_median_denoise":  median_denoise(img),
        "6_sharpened":       sharpen(img),
        "7_canny_edges":     canny_edges(img),
        "8_sobel_edges":     sobel_edges(img),
        "9_morphological":   morphological_ops(img),
        "10_contrast_stretch": contrast_stretching(img),
        "11_gamma_correction": gamma_correction(img),
    }
    result = {}
    for key, processed_img in steps.items():
        result[key] = {
            "image": img_to_base64(processed_img),
            "histogram": histogram_data(processed_img)
        }
    return result