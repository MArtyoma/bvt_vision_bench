"""Единый расчёт метрик детекции — одинаковый для всех НЕ-YOLO моделей.

- mAP@50 и mAP@50-95: torchmetrics.detection.MeanAveragePrecision (COCO-стиль),
  напрямую сопоставимо с mAP от ultralytics.
- Precision / Recall / F1: собственный жадный матчер при рабочей точке
  (conf_thres, iou_thres) — как операционная точка YOLO. Значения усредняются
  по классам (macro), как box.mp / box.mr в ultralytics → сопоставимо.

Метки внутри — torchvision (1..K, 0=фон). Имена классов берутся из KITTI_CLASSES
по индексу (label-1).
"""
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from src.dataset.kitti import KITTI_CLASSES


class DetectionEvaluator:
    """Аккумулирует предсказания/GT по батчам и считает единые метрики."""

    def __init__(self, conf_thres=0.25, iou_thres=0.5):
        self.conf, self.iou = conf_thres, iou_thres
        # 0.5:0.95 (map, map_50, per-class 50-95) + отдельный [0.5] для per-class @50
        self.map_full = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        self.map_50 = MeanAveragePrecision(iou_type="bbox", class_metrics=True,
                                           iou_thresholds=[0.5])
        # SSD может отдавать >100 детекций/изобр — на COCO-mAP (top-100) не влияет
        self.map_full.warn_on_many_detections = False
        self.map_50.warn_on_many_detections = False
        n = len(KITTI_CLASSES)
        self.tp = torch.zeros(n)
        self.fp = torch.zeros(n)
        self.fn = torch.zeros(n)

    @torch.no_grad()
    def update(self, preds, targets):
        """preds/targets — списки dict {boxes, scores?, labels} (на любом device)."""
        # под autocast боксы/скоры могут быть fp16 -> приводим к float32 (box_iou
        # и torchmetrics требуют единый dtype с GT); метки оставляем int64
        def _cpu(v):
            v = v.detach().cpu()
            return v.float() if v.is_floating_point() else v
        preds = [{k: _cpu(v) for k, v in p.items()} for p in preds]
        targets = [{k: _cpu(v) for k, v in t.items() if k in ("boxes", "labels")}
                   for t in targets]
        self.map_full.update(preds, targets)
        self.map_50.update(preds, targets)
        for p, t in zip(preds, targets):
            self._match(p, t)

    def _match(self, p, t):
        """Жадный матч по рабочей точке -> накопление TP/FP/FN по классам."""
        keep = p["scores"] >= self.conf
        pb, pl = p["boxes"][keep], p["labels"][keep]
        # по убыванию уверенности
        order = p["scores"][keep].argsort(descending=True)
        pb, pl = pb[order], pl[order]
        gb, gl = t["boxes"], t["labels"]
        matched = torch.zeros(len(gb), dtype=torch.bool)

        for cls in pl.unique().tolist():
            gi = (gl == cls).nonzero(as_tuple=True)[0]  # GT данного класса
            pi = (pl == cls).nonzero(as_tuple=True)[0]  # предсказания данного класса
            if len(gi) == 0:
                self.fp[cls - 1] += len(pi)
                continue
            ious = box_iou(pb[pi], gb[gi])
            for row in range(len(pi)):
                j = int(ious[row].argmax())
                if ious[row, j] >= self.iou and not matched[gi[j]]:
                    matched[gi[j]] = True
                    self.tp[cls - 1] += 1
                else:
                    self.fp[cls - 1] += 1
        # непокрытые GT (в т.ч. классы без предсказаний) -> FN
        for j in range(len(gb)):
            if not matched[j]:
                self.fn[gl[j] - 1] += 1

    def compute(self):
        mf = self.map_full.compute()
        m50 = self.map_50.compute()

        def per_cls(metric_out, key):
            """label -> значение метрики per-class (map_per_class + classes)."""
            classes = metric_out["classes"].tolist()
            vals = metric_out[key].tolist()
            if not isinstance(vals, list):
                vals = [vals]
            return {c: v for c, v in zip(classes, vals)}

        pc_full = per_cls(mf, "map_per_class")     # 50-95 per-class
        pc_50 = per_cls(m50, "map_per_class")      # 50 per-class

        prec = self.tp / (self.tp + self.fp).clamp(min=1e-9)
        rec = self.tp / (self.tp + self.fn).clamp(min=1e-9)
        present = (self.tp + self.fn) > 0          # классы с GT
        mp = float(prec[present].mean()) if present.any() else 0.0
        mr = float(rec[present].mean()) if present.any() else 0.0
        f1 = 2 * mp * mr / (mp + mr) if (mp + mr) > 0 else 0.0

        per_class = {}
        for cls_idx, name in enumerate(KITTI_CLASSES):
            label = cls_idx + 1
            if not present[cls_idx]:
                continue
            per_class[name] = {
                "mAP50": round(_clean(pc_50.get(label, -1)), 4),
                "mAP50-95": round(_clean(pc_full.get(label, -1)), 4),
                "precision": round(float(prec[cls_idx]), 4),
                "recall": round(float(rec[cls_idx]), 4),
            }

        return {
            "metrics": {
                "mAP50": round(float(mf["map_50"]), 4),
                "mAP50-95": round(float(mf["map"]), 4),
                "precision": round(mp, 4),
                "recall": round(mr, 4),
                "f1": round(f1, 4),
                # разбивка mAP@[.5:.95] по размеру объекта (COCO: small <32²px,
                # medium 32²–96², large >96²) — анализ мелких объектов KITTI
                "mAP_small": round(_clean(mf["map_small"]), 4),
                "mAP_medium": round(_clean(mf["map_medium"]), 4),
                "mAP_large": round(_clean(mf["map_large"]), 4),
            },
            "per_class": per_class,
        }


def _clean(v):
    """torchmetrics ставит -1 для классов без валидных детекций -> 0.0."""
    return 0.0 if v is None or v < 0 else float(v)
