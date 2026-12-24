import base64
import json
import os
import threading

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

MODELS_DIR = "/app/models"
NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))
DETECT_SIZE = 320
MARGIN = 0.10

cv2.setNumThreads(NUM_THREADS)

with open(f"{MODELS_DIR}/config.json", encoding="utf-8") as file:
    config = json.load(file)

with open(f"{MODELS_DIR}/preprocessor_config.json", encoding="utf-8") as file:
    preprocessor = json.load(file)

labels = {int(key): value for key, value in config["id2label"].items()}

size = preprocessor.get("size", 224)
input_size = (size["width"], size["height"]) if isinstance(size, dict) else (size, size)
image_mean = np.array(preprocessor.get("image_mean", [0.5] * 3), dtype=np.float32)
image_std = np.array(preprocessor.get("image_std", [0.5] * 3), dtype=np.float32)
rescale_factor = preprocessor.get("rescale_factor", 1 / 255)

options = ort.SessionOptions()
options.intra_op_num_threads = NUM_THREADS
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    f"{MODELS_DIR}/vit_w8.onnx", options, providers=["CPUExecutionProvider"]
)

face_detector = cv2.FaceDetectorYN.create(
    f"{MODELS_DIR}/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7, 0.3, 5000
)
detector_lock = threading.Lock()


def check_status():
    return f"ViT ready ({len(labels)} labels)"


def detect_faces(img):
    height, width = img.shape[:2]
    small = cv2.resize(img, (DETECT_SIZE, DETECT_SIZE))

    with detector_lock:
        face_detector.setInputSize((DETECT_SIZE, DETECT_SIZE))
        faces = face_detector.detect(small)[1]

    if faces is None:
        return []

    scale_x = width / DETECT_SIZE
    scale_y = height / DETECT_SIZE
    boxes = []

    for face in faces:
        x, y, w_box, h_box = face[:4]
        margin_x = w_box * MARGIN / 2
        margin_y = h_box * MARGIN / 2
        x_new = max(0, x - margin_x)
        y_new = max(0, y - margin_y)
        w_new = min(DETECT_SIZE - x_new, w_box + margin_x * 2)
        h_new = min(DETECT_SIZE - y_new, h_box + margin_y * 2)

        x1 = int(x_new * scale_x)
        y1 = int(y_new * scale_y)
        x2 = x1 + int(w_new * scale_x)
        y2 = y1 + int(h_new * scale_y)

        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    return boxes


def classify_faces(img, boxes):
    batch = np.empty((len(boxes), input_size[1], input_size[0], 3), dtype=np.float32)

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        rgb = Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        batch[i] = np.asarray(rgb.resize(input_size, Image.BILINEAR))

    batch = (batch * rescale_factor - image_mean) / image_std
    batch = np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype=np.float32)

    logits = session.run(["logits"], {"pixel_values": batch})[0]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def predict_emotion(pil_image):
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    img = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)

    boxes = detect_faces(img)

    if not boxes:
        return {"faces": [], "image": None}

    probs = classify_faces(img, boxes)
    results = []

    for i, ((x1, y1, x2, y2), prob) in enumerate(zip(boxes, probs), start=1):
        best = int(prob.argmax())
        emotion = labels[best]

        results.append({
            "face": i,
            "emotion": emotion,
            "confidence": round(float(prob[best]), 2)
        })

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(img, emotion, (x1, max(25, y1 - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

    ok, buffer = cv2.imencode(".jpg", img)

    if not ok:
        raise RuntimeError("Échec de l'encodage JPEG")

    return {"faces": results, "image": base64.b64encode(buffer).decode("ascii")}
