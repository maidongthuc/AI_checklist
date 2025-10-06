from ultralytics import YOLO
from PIL import Image
import torch
import cv2
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model_cut = YOLO("best_cut_ap_suat_khi_2.pt")
model_read = YOLO("best_read_ap_suat_khi.pt")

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
            filename = f"cropped_clock_ap_suat_khi_{idx+1}.jpg"
            cropped_img.save(filename)
            label_path_dict[label] = filename
            print(f"Saved {filename} with label: {label}")
        return label_path_dict
    else:
        return "No bounding box detected."
    
def read_analog_clock(image_path):
    # Run read_digital_clock(image_model) to get results
    img = cv2.imread(image_path)
    results = model_read(image_path)
    result_final = {}

    boxes   = results[0].boxes.xyxy.cpu().numpy()   # [x1, y1, x2, y2]
    classes = results[0].boxes.cls.cpu().numpy()    # class IDs
    scores  = results[0].boxes.conf.cpu().numpy()   # confidence scores
    names   = results[0].names                      # class names dict

    for (box, cls_id, score) in zip(boxes, classes, scores):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2  # center x
        cy = (y1 + y2) / 2  # center y
        label = names[int(cls_id)]

        # Nếu label chưa có hoặc score lớn hơn score hiện tại → cập nhật
        if label not in result_final or score > result_final[label]["score"]:
            result_final[label] = {
                "center": (float(cx), float(cy)),
                "score":  float(score)
            }

    O = result_final['duoi_kim']['center']
    A = result_final['5']['center']
    B = result_final['7']['center']
    C = result_final['dau_kim']['center']

    OA = vec(O, A)
    OB = vec(O, B)
    OC = vec(O, C)

    g_OA_OB = angle_between(OA, OB)
    g_OB_OC = angle_between(OB, OC)
    g_OA_OC = angle_between(OA, OC)

    value = ((g_OA_OC*200)/g_OA_OB)/100
    if round(g_OA_OB, 3) == round(g_OA_OC + g_OB_OC, 3):
        value = value + 5
    if round(g_OA_OC, 3) == round(g_OA_OB + g_OB_OC, 3):
        value = value + 5
    if round(g_OB_OC, 3) == round(g_OA_OB + g_OA_OC, 3):
        value = 5 - value

    return value

response = read_clock("clock_app_suatr_khi.jpg")
print(read_analog_clock(response['gause']))