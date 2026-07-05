"""KITTI в COCO-формате -> torchvision Dataset детекции.

Читает annotations/instances_{split}.json (создан prepare_kitti.py) и отдаёт
пары (image_tensor[C,H,W] float 0..1, target). target — dict в формате
torchvision: boxes[N,4] xyxy (пиксели), labels[N] (1..num_classes; 0 = фон).

Категории в JSON — это KITTI cls_id (0..7). Torchvision требует метки 1..K с 0=фон,
поэтому здесь сдвигаем: label = category_id + 1.

Запуск как модуль не предполагается — импортируется тренировкой/оценкой.
"""
import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.dataset.kitti import KITTI_CLASSES

# torchvision-метка = KITTI cls_id + 1 (0 зарезервирован под фон)
NUM_CLASSES = len(KITTI_CLASSES)          # 8 «настоящих» классов
NUM_CLASSES_BG = NUM_CLASSES + 1          # +1 фон, для голов классификации


class CocoDetKitti(Dataset):
    """Датасет детекции из COCO-JSON KITTI. train=True добавляет hflip-аугментацию."""

    def __init__(self, ann_path, train=False):
        with open(ann_path) as f:
            coco = json.load(f)
        self.train = train
        self.images = {im["id"]: im for im in coco["images"]}
        self.ids = sorted(self.images)
        # аннотации по image_id
        self.anns = {i: [] for i in self.ids}
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)
        # директория JSON — на случай относительных file_name
        self.base = os.path.dirname(os.path.dirname(os.path.abspath(ann_path)))

    def __len__(self):
        return len(self.ids)

    def _path(self, im):
        fn = im["file_name"]
        return fn if os.path.isabs(fn) else os.path.join(self.base, fn)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        im = self.images[img_id]
        pil = Image.open(self._path(im)).convert("RGB")
        W, H = pil.size

        boxes, labels = [], []
        for a in self.anns[img_id]:
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])          # xywh -> xyxy
            labels.append(a["category_id"] + 1)          # +1: фон=0

        img = torch.from_numpy(_to_chw_float(pil))       # [C,H,W] 0..1
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if self.train and boxes.numel() and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])              # горизонтальный флип
            x1 = boxes[:, 0].clone()
            boxes[:, 0] = W - boxes[:, 2]
            boxes[:, 2] = W - x1

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
        }
        return img, target


def _to_chw_float(pil):
    import numpy as np
    arr = np.asarray(pil, dtype="float32") / 255.0       # HWC
    return arr.transpose(2, 0, 1).copy()                 # CHW


def collate(batch):
    """torchvision-детекторы ждут списки (изображения разного размера)."""
    return tuple(zip(*batch))
