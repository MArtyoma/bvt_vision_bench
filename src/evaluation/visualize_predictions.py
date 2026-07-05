"""Визуализация предсказаний моделей на тест-кадрах KITTI (ТЗ §8.6, §11.5).

Строит сравнительную сетку: строки — выбранные тест-изображения, столбцы —
эталон (GT) и предсказания каждой модели. Позволяет визуально сопоставить, как
разные детекторы видят одну и ту же сцену (пропуски, ложные срабатывания, точность
локализации). Один из ключевых качественных артефактов отчёта.

Запуск (в контейнере, после обучения моделей):
  ./run.sh python src/evaluation/visualize_predictions.py
  ./run.sh python src/evaluation/visualize_predictions.py --n 4 --conf 0.4
  ./run.sh python src/evaluation/visualize_predictions.py --models yolov8s detr
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import CocoDetKitti  # noqa: E402
from src.dataset.kitti import KITTI_CLASSES  # noqa: E402
from src.evaluation.predictors import build_predictor, default_weights  # noqa: E402
from src.utils.plotting import save_fig, set_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"
ALL_MODELS = ["yolov8s", "faster_rcnn", "retinanet", "ssdlite", "detr"]
# 8 различимых цветов по классам (tab10 без серого/жёлтого для контраста на дороге)
PALETTE = ["#e6194B", "#3cb44b", "#4363d8", "#f58231",
           "#911eb4", "#42d4f4", "#f032e6", "#000075"]


def draw(ax, img, boxes, labels, scores=None, conf=0.0):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for i in range(len(boxes)):
        if scores is not None and float(scores[i]) < conf:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        c = PALETTE[int(labels[i]) % len(PALETTE)]
        ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                        fill=False, edgecolor=c, linewidth=1.4))
        tag = KITTI_CLASSES[int(labels[i])]
        if scores is not None:
            tag += f" {float(scores[i]):.2f}"
        ax.text(x1, max(y1 - 2, 0), tag, color="white", fontsize=5.5,
                bbox=dict(facecolor=c, edgecolor="none", pad=0.4, alpha=0.85))


def pick_images(ds, n):
    """Выбрать n «богатых» сцен: детерминированно по числу объектов (ранги 4,8,12,...)."""
    order = sorted(ds.ids, key=lambda i: -len(ds.anns[i]))
    picks = [order[min(4 * (k + 1), len(order) - 1)] for k in range(n)]
    return picks


def main():
    cfg = yaml.safe_load(CFG.read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="сколько тест-кадров")
    ap.add_argument("--conf", type=float, default=0.4, help="порог conf для отрисовки предсказаний")
    ap.add_argument("--models", nargs="*", default=None, help="какие модели (по умолчанию — все с весами)")
    args = ap.parse_args()

    device = "cuda"
    imgsz = cfg["data"]["img_size"]
    ann = ROOT / cfg["data"]["coco_ann"]
    ds = CocoDetKitti(ann / "instances_test.json", train=False)

    models = args.models or [m for m in ALL_MODELS if default_weights(m).exists()]
    missing = [m for m in (args.models or []) if not default_weights(m).exists()]
    for m in missing:
        print(f"[пропуск] {m}: нет весов")
    models = [m for m in models if default_weights(m).exists()]
    print(f"Модели: {models}")

    img_ids = pick_images(ds, args.n)
    cols = ["GT"] + models
    set_style()
    fig, axes = plt.subplots(args.n, len(cols),
                             figsize=(3.2 * len(cols), 2.0 * args.n), squeeze=False)

    # предсказания по одной модели за раз (экономим память GPU)
    preds = {}
    for m in models:
        predict = build_predictor(m, device=device, imgsz=imgsz)
        preds[m] = {iid: predict(ds._path(ds.images[iid])) for iid in img_ids}

    for r, iid in enumerate(img_ids):
        pil = Image.open(ds._path(ds.images[iid])).convert("RGB")
        # GT-панель
        gb = torch.tensor([[a["bbox"][0], a["bbox"][1],
                            a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                           for a in ds.anns[iid]]).reshape(-1, 4)
        gl = torch.tensor([a["category_id"] for a in ds.anns[iid]], dtype=torch.int64)
        draw(axes[r][0], pil, gb, gl)
        if r == 0:
            axes[r][0].set_title("GT (эталон)", fontsize=10)
        for c, m in enumerate(models, start=1):
            b, l, s = preds[m][iid]
            draw(axes[r][c], pil, b, l, s, conf=args.conf)
            if r == 0:
                axes[r][c].set_title(m, fontsize=10)

    # общая легенда классов
    handles = [mpatches.Patch(color=PALETTE[i], label=KITTI_CLASSES[i])
               for i in range(len(KITTI_CLASSES))]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Предсказания моделей на тест-кадрах KITTI (conf ≥ {args.conf})",
                 y=1.01, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "detections_comparison")


if __name__ == "__main__":
    main()
