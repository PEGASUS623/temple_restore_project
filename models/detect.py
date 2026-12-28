"""Damage detection module. Usage: python models/detect.py photo.jpg"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"
TILE = 640      # tile size in pixels
STRIDE = 480    # step between tiles (160 px overlap)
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


def _predict(img, conf, imgsz, left=0, top=0):
    """Run the model on img and return boxes in full-image coordinates."""
    result = _get_model()(img, conf=conf, iou=0.4, imgsz=imgsz, verbose=False)[0]
    found = []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        found.append((result.names[int(b.cls)], float(b.conf),
                      [x1 + left, y1 + top, x2 + left, y2 + top]))
    return found


def _is_duplicate(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    # high overlap, or one box mostly inside the other (cut off at a tile edge)
    return inter / (area_a + area_b - inter) > 0.4 or inter / min(area_a, area_b) > 0.7


def _merge(found):
    """Keep the most confident box among same-class duplicates."""
    kept = []
    for label, score, box in sorted(found, key=lambda f: f[1], reverse=True):
        if not any(label == k[0] and _is_duplicate(box, k[2]) for k in kept):
            kept.append((label, score, box))
    return kept


def detect_damage(image_path, conf=0.15):
    path = Path(image_path)
    # apply the phone's rotation tag, then use RGB
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = img.size

    # pass 1: whole image at a larger size
    found = _predict(img, conf, 1280)

    # pass 2: overlapping tiles
    for top in range(0, max(height - (TILE - STRIDE), 1), STRIDE):
        for left in range(0, max(width - (TILE - STRIDE), 1), STRIDE):
            tile = img.crop((left, top, min(left + TILE, width), min(top + TILE, height)))
            found += _predict(tile, conf, TILE, left, top)

    detections = []
    draw = ImageDraw.Draw(img)
    # label size grows with the photo, so it stays readable when shrunk
    font_size = max(18, max(width, height) // 45)
    font = ImageFont.load_default(size=font_size)  # needs Pillow 10.1+
    line = max(3, font_size // 8)
    labels = []
    for label, score, xyxy in _merge(found):
        box = [round(v) for v in xyxy]
        detections.append({
            "label": label,
            "confidence": round(score, 3),
            "severity": _severity(box, width, height),
            "box": box,  # [x1, y1, x2, y2] in pixels
        })
        draw.rectangle(box, outline="red", width=line)
        labels.append((box, f"{label} {score:.2f}"))

    # drawn after all boxes, so box lines don't cross the text
    for box, text in labels:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        w, h = r - l + 2 * line, b - t + 2 * line
        x = max(0, min(box[0], width - w))
        y = box[1] - h if box[1] >= h else box[1]
        draw.rectangle([x, y, x + w, y + h], fill="red")
        draw.text((x + line - l, y + line - t), text, fill="white", font=font)

    annotated = path.with_name(f"{path.stem}_annotated.jpg")
    img.save(annotated, quality=95)

    return {"annotated_image": str(annotated), "detections": detections}


if __name__ == "__main__":
    print(json.dumps(detect_damage(sys.argv[1]), indent=2))
