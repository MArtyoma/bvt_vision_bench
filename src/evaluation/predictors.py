"""Единый интерфейс предсказаний для всех 5 моделей (для визуализации и confusion).

`build_predictor(name, weights, device)` возвращает функцию:
    predict(image_path) -> (boxes_xyxy[N,4], labels[N] в 0..7, scores[N])   (torch.Tensor, CPU)
Боксы — в ИСХОДНЫХ пиксельных координатах изображения; метки приведены к единому
пространству KITTI 0..7 (Car..Misc), чтобы отрисовка/матчинг были одинаковы для всех
фреймворков (torchvision 1..8→0..7, YOLO 0..7, DETR 0..7).

Используется в:
  src/evaluation/visualize_predictions.py  — отрисовка предсказаний (ТЗ §8.6)
  src/evaluation/confusion.py              — матрица ошибок по классам (ТЗ §8.6/§2)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import NUM_CLASSES_BG  # noqa: E402
from src.dataset.kitti import KITTI_CLASSES  # noqa: E402
from src.models.registry import TORCHVISION_MODELS, build_torchvision  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CKPT = "facebook/detr-resnet-50"


def _pil_to_tensor(pil):
    arr = np.asarray(pil, dtype="float32") / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())      # [C,H,W]


def default_weights(name):
    if name in TORCHVISION_MODELS:
        return ROOT / "results" / "logs" / name / "best.pt"
    if name == "detr":
        return ROOT / "results" / "logs" / "detr" / "best.pt"
    return ROOT / "results" / "logs" / name / "weights" / "best.pt"


def build_predictor(name, weights=None, device="cuda", imgsz=640):
    """Вернуть predict(image_path)->(boxes_xyxy, labels_0..7, scores) для модели."""
    weights = Path(weights) if weights else default_weights(name)
    if not weights.exists():
        raise FileNotFoundError(f"Не найдены веса {name}: {weights}")

    if name in TORCHVISION_MODELS:
        model = build_torchvision(name, NUM_CLASSES_BG).to(device).eval()
        model.load_state_dict(torch.load(weights, map_location=device))

        @torch.no_grad()
        def predict(path):
            pil = Image.open(path).convert("RGB")
            t = _pil_to_tensor(pil).to(device)
            with torch.autocast("cuda"):
                out = model([t])[0]
            # torchvision отдаёт боксы в исходных координатах; метки 1..8 -> 0..7
            return (out["boxes"].cpu().float(),
                    out["labels"].cpu().to(torch.int64) - 1,
                    out["scores"].cpu().float())
        return predict

    if name == "detr":
        from transformers import AutoImageProcessor, DetrForObjectDetection
        processor = AutoImageProcessor.from_pretrained(CKPT)
        id2label = {i: c for i, c in enumerate(KITTI_CLASSES)}
        model = DetrForObjectDetection.from_pretrained(
            CKPT, num_labels=len(KITTI_CLASSES), id2label=id2label,
            label2id={c: i for i, c in id2label.items()},
            ignore_mismatched_sizes=True)
        model.load_state_dict(torch.load(weights, map_location=device))
        model.to(device).eval()

        @torch.no_grad()
        def predict(path):
            pil = Image.open(path).convert("RGB")
            W, H = pil.size
            enc = processor(images=pil, return_tensors="pt")
            with torch.autocast("cuda"):
                out = model(pixel_values=enc["pixel_values"].to(device))
            res = processor.post_process_object_detection(
                out, threshold=0.0, target_sizes=torch.tensor([[H, W]]).to(device))[0]
            # DETR метки уже 0..7
            return (res["boxes"].cpu().float(),
                    res["labels"].cpu().to(torch.int64),
                    res["scores"].cpu().float())
        return predict

    # ultralytics YOLO
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def predict(path):
        r = model.predict(path, conf=0.001, iou=0.7, imgsz=imgsz,
                          device=device, verbose=False)[0]
        b = r.boxes
        return (b.xyxy.cpu().float(),
                b.cls.cpu().to(torch.int64),                 # YOLO уже 0..7
                b.conf.cpu().float())
    return predict
