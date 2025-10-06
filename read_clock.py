

from ultralytics import YOLO
from PIL import Image
import torch
import cv2
import numpy as np
# Use CUDA if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model_cut = YOLO("best_crop_clock.pt")
model_cut.to(device)
model_daukim = YOLO("best_daukim.pt")
model_daukim.to(device)
model_ocr_7seg = YOLO("model_ocr_7seg.pt")
model_ocr_7seg.to(device)

def vec(P, Q):
    """Vector PQ = Q - P"""
    return np.asarray(Q, dtype=float) - np.asarray(P, dtype=float)

def angle_between(u, v, signed=False):
    """
    u, v: vectơ (2D hoặc 3D).
    signed: nếu True và 2D -> trả về góc có hướng (-180..180], ngược chiều kim đồng hồ là dương.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        raise ValueError("Không thể tính góc với vectơ độ dài 0.")

    dot = np.dot(u, v)
    cos_theta = np.clip(dot / (nu * nv), -1.0, 1.0)

    if signed and u.shape[0] == 2 and v.shape[0] == 2:
        # 2D signed angle dùng atan2(sin, cos)
        z = u[0]*v[1] - u[1]*v[0]          # thành phần z của u × v trong 2D
        sin_theta = z / (nu * nv)
        return np.degrees(np.arctan2(sin_theta, cos_theta))
    else:
        return np.degrees(np.arccos(cos_theta))
def read_clock(image_path):
    # Run YOLO model to get results
    results = model_cut(image_path)
    # Get all bounding boxes and class info
    boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes is not None else None
    classes = results[0].boxes.cls.cpu().numpy() if results and results[0].boxes is not None else None
    names = results[0].names if results else None

    if boxes is not None and len(boxes) > 0:
        img = Image.open(image_path)
        label_path_dict = {}
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            cropped_img = img.crop((x1, y1, x2, y2))
            label = names[int(classes[idx])] if names is not None else str(classes[idx])
            filename = f"cropped_clock_{idx+1}.jpg"
            cropped_img.save(filename)
            label_path_dict[label] = filename
            print(f"Saved {filename} with label: {label}")
        return label_path_dict
    else:
        return "No bounding box detected."
def read_analog_clock(image_path):
    # Runread_digital_clock(image_model  get results
    img = cv2.imread(image_path)
    result = model_daukim(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_green = np.array([50, 40, 40], dtype=np.uint8)
    upper_green = np.array([100, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

    centers = []
    result_final = {}
    for i, cnt in enumerate(contours_sorted, 1):
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)

        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            # print(cx, cy)
            centers.append((cx, cy))
    # print(centers)
    if centers[0][0] < centers[1][0]:
        result_final['s3'] = centers[0]
        result_final['s4'] = centers[1]
    else:
        result_final['s3'] = centers[1]
        result_final['s4'] = centers[0]

    boxes = result[0].boxes.xyxy.cpu().numpy()  # dạng [x1, y1, x2, y2]
    classes = result[0].boxes.cls.cpu().numpy() # Get class IDs
    names = result[0].names # Get class names dictionary

    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        centers.append((cx, cy))
        label = names[int(classes[i-1])] # Get label using class ID
        result_final[label] = (cx, cy)
    O = result_final['duoi_kim']
    A = result_final['s3']
    B = result_final['s4']
    C = result_final['dau_kim']

    OA = vec(O, A)
    OB = vec(O, B)
    OC = vec(O, C)

    g_OA_OB = angle_between(OA, OB)
    g_OB_OC = angle_between(OB, OC)
    g_OA_OC = angle_between(OA, OC)

    value = ((g_OA_OC*200)/g_OA_OB)/100
    if round(g_OA_OB, 3) == round(g_OA_OC + g_OB_OC, 3):
        value = value + 3
    if round(g_OA_OC, 3) == round(g_OA_OB + g_OB_OC, 3):
        value = value + 3
    if round(g_OB_OC, 3) == round(g_OA_OB + g_OA_OC, 3):
        value = 3 - value

    return value
def read_digital_clock(image_path):
    # Run YOLO model to get results
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold (Otsu)
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    thresh_3ch = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    
    results = model_ocr_7seg(thresh_3ch)
    predictions = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                prediction = {
                    "box": box.xyxy[0].tolist(),
                    "label": model_ocr_7seg.names[int(box.cls[0])]
                }
                predictions.append(prediction)

    # Sort predictions by the x1 coordinate
    predictions_sorted = sorted(predictions, key=lambda x: x['box'][0])

    # Combine labels into a single string
    combined_labels_str = "".join([p['label'] for p in predictions_sorted])

    # Convert the combined labels string to an integer
    combined_labels_int = int(combined_labels_str)

    print(f"Combined Labels as Integer: {combined_labels_int/100}")

response = read_clock("f8eb6a35147c9e22c76d.jpg")
print(read_analog_clock(response['analog_clock']))
print(read_digital_clock(response['digital_clock']))
