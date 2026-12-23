"""Detect food and estimate the mass of each detected portion in grams."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from food_classes import FOOD_CLASSES

MODELS_DIR = Path(__file__).resolve().parent / "models"
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
META_MEAN = np.array([230187.149645, 0.762236, 117.990822, 0.774815], dtype=np.float32)
META_STD = np.array([251482.752087, 0.326101, 31.697426, 0.266599], dtype=np.float32)


def regression_inputs(crop_rgb, class_id):
    height, width = crop_rgb.shape[:2]
    # The original inference code uses height / width for this checkpoint.
    meta = np.array([height * width, height / width, crop_rgb.mean(), FOOD_CLASSES[class_id][1]],
                    dtype=np.float32)
    image = cv2.resize(crop_rgb, (224, 224)).astype(np.float32)
    image = (image / 255.0 - IMAGE_MEAN) / IMAGE_STD
    return {
        "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None]),
        "food_type": np.array([class_id], dtype=np.int64),
        "meta": ((meta - META_MEAN) / META_STD)[None],
    }


class FoodWeightPredictor:
    def __init__(self, models_dir=MODELS_DIR, device=None):
        from ultralytics import YOLO

        models_dir = Path(models_dir)
        for filename in ("YOLOv12XL.pt", "supernet.onnx", "supernet.onnx.data"):
            if not (models_dir / filename).is_file():
                raise FileNotFoundError(models_dir / filename)
        self.detector = YOLO(str(models_dir / "YOLOv12XL.pt"))
        names = {i: name for i, (name, _) in enumerate(FOOD_CLASSES)}
        if self.detector.names != names:
            raise ValueError("Detector class IDs must match the SuperNet class order in food_classes.py")
        self.regressor = ort.InferenceSession(str(models_dir / "supernet.onnx"),
                                              providers=["CPUExecutionProvider"])
        self.device = device

    def predict(self, image_bgr, threshold=0.8):
        """Return one record per detected portion. Coordinates refer to the input image."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        result = self.detector.predict(image_bgr, conf=threshold, imgsz=640,
                                       device=self.device, verbose=False)[0]
        height, width = image_bgr.shape[:2]
        detections = []
        for row in result.boxes.data.cpu().numpy():
            x1, y1, x2, y2 = np.clip(row[:4], 0, [width, height, width, height]).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(row[5])
            crop_rgb = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            weight, = self.regressor.run(["weight"], regression_inputs(crop_rgb, class_id))
            detections.append({
                "class_id": class_id,
                "class_name": FOOD_CLASSES[class_id][0],
                "bbox_xyxy": [int(coord) for coord in (x1, y1, x2, y2)],
                "confidence": float(row[4]),
                "weight_g": float(weight.item()),
            })
        return detections


def save_annotation(image_bgr, detections, path):
    canvas = image_bgr.copy()
    scale = max(0.5, min(canvas.shape[:2]) / 1000)
    thickness = max(1, round(2 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (34, 106, 44)
    for item in detections:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        label = f"{item['class_name']}  {item['weight_g']:.1f} g  ({item['confidence']:.2f})"
        (w, h), baseline = cv2.getTextSize(label, font, scale, thickness)
        x = max(0, min(x1, canvas.shape[1] - w - 8))
        y = max(y1, h + baseline + 8)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        cv2.rectangle(canvas, (x, y - h - baseline - 8), (x + w + 8, y), color, -1)
        cv2.putText(canvas, label, (x + 4, y - baseline - 4), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img", type=Path, required=True)
    parser.add_argument("--thresh", type=float, default=0.8, help="Detector confidence threshold")
    parser.add_argument("--device", help="Detector device, e.g. cpu or 0 for the first GPU")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output", type=Path, help="Save a copy with bounding boxes and weights")
    args = parser.parse_args()
    if not 0 <= args.thresh <= 1:
        parser.error("--thresh must be between 0 and 1")
    if args.output and args.img.resolve() == args.output.resolve():
        parser.error("Choose a different path for --output to preserve the input image")
    image = cv2.imread(str(args.img))
    if image is None:
        parser.error(f"Cannot read image: {args.img}")
    with redirect_stdout(sys.stderr):
        predictor = FoodWeightPredictor(args.models_dir, args.device)
        detections = predictor.predict(image, args.thresh)
    if args.output:
        save_annotation(image, detections, args.output)
    print(json.dumps(detections, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
