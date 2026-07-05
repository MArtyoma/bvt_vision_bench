"""Утилиты датасета KITTI (2D object detection).

Формат метки KITTI (одна строка = один объект):
  type truncated occluded alpha  x1 y1 x2 y2  h w l  X Y Z  rotation_y
Нас интересуют type и bbox в пикселях (x1,y1,x2,y2). DontCare отбрасываем.
"""
from dataclasses import dataclass
from pathlib import Path

# Используемые классы (порядок = class_id). DontCare исключён.
KITTI_CLASSES = [
    "Car", "Van", "Truck", "Pedestrian",
    "Person_sitting", "Cyclist", "Tram", "Misc",
]
CLASS_TO_ID = {c: i for i, c in enumerate(KITTI_CLASSES)}
IGNORE = {"DontCare"}


@dataclass
class Box:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float


def parse_label_file(path):
    """Разобрать .txt метку KITTI -> список Box (без DontCare)."""
    boxes = []
    text = Path(path).read_text().strip()
    if not text:
        return boxes
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        cls = p[0]
        if cls in IGNORE or cls not in CLASS_TO_ID:
            continue
        x1, y1, x2, y2 = map(float, p[4:8])
        boxes.append(Box(CLASS_TO_ID[cls], x1, y1, x2, y2))
    return boxes


def clamp_box(box, img_w, img_h, min_size=2.0):
    """Очистка: клиппинг к границам изображения; None для вырожденных боксов."""
    x1 = min(max(box.x1, 0.0), img_w)
    y1 = min(max(box.y1, 0.0), img_h)
    x2 = min(max(box.x2, 0.0), img_w)
    y2 = min(max(box.y2, 0.0), img_h)
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return Box(box.cls_id, x1, y1, x2, y2)


def to_yolo(box, img_w, img_h):
    """Box (пиксели) -> (cls_id, cx, cy, w, h) нормированные [0,1] (формат YOLO)."""
    cx = (box.x1 + box.x2) / 2 / img_w
    cy = (box.y1 + box.y2) / 2 / img_h
    w = (box.x2 - box.x1) / img_w
    h = (box.y2 - box.y1) / img_h
    return box.cls_id, cx, cy, w, h
