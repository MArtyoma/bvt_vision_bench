"""Проверка, что ultralytics YOLO обучается на iGPU (ROCm) end-to-end, + замер скорости.

Тренирует YOLOv8s на крошечном coco8 (авто-загрузка ~1 МБ) 3 эпохи. Ultralytics
сам выведет ms/img для препроцессинга/inference/loss и итоговую скорость.

Запуск:  ./run.sh python bench/bench_yolo.py
"""
import torch
from ultralytics import YOLO

print("cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))

model = YOLO("yolov8s.pt")          # предобученные веса (авто-загрузка ~22 МБ)
model.train(
    data="coco8.yaml",
    epochs=3,
    imgsz=640,
    batch=16,
    device=0,
    workers=4,
    amp=True,
    project="results/logs",
    name="bench_yolo",
    exist_ok=True,
)
