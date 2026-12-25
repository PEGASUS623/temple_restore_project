"""Damage detection module. Usage: python models/detect.py photo.jpg"""
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"
_model = None


def _get_model():
    global _model
    if _model is None:  # load once, reuse for every request
        _model = YOLO(str(MODEL_PATH))
    return _model


def _severity(box, width, height):
    # Rough rule based on box area relative to the image, not a structural assessment
    x1, y1, x2, y2 = box
    ratio = (x2 - x1) * (y2 - y1) / (width * height)
    if ratio > 0.15:
        return "High"
    if ratio > 0.05:
        return "Medium"
    return "Low"


def detect_damage(image_path, conf=0.25):
    result = _get_model()(str(image_path), conf=conf, iou=0.4, verbose=False)[0]
    height, width = result.orig_shape

    detections = []
    for b in result.boxes:
        box = [round(v) for v in b.xyxy[0].tolist()]
        detections.append({
            "label": result.names[int(b.cls)],
            "confidence": round(float(b.conf), 3),
            "severity": _severity(box, width, height),
            "box": box,  # [x1, y1, x2, y2] in pixels
        })

    path = Path(image_path)
    annotated = path.with_name(f"{path.stem}_annotated.jpg")
    cv2.imwrite(str(annotated), result.plot())

    return {"annotated_image": str(annotated), "detections": detections}


if __name__ == "__main__":
    print(json.dumps(detect_damage(sys.argv[1]), indent=2))
