"""Матрица ошибок (confusion matrix) детектора по классам KITTI (ТЗ §8.6, §2).

Зачем: mAP усредняет качество, но не показывает, КАКИЕ классы путаются между собой
и где источник ошибок (пропуски vs ложные срабатывания). Матрица ошибок — прямой
инструмент «анализа ошибок» (§8.6) и раскрытие аспекта «классификация» (§2): в
детекции классификация встроена — каждому найденному боксу присваивается класс.

Логика (как в стандартной confusion matrix для детекции, ср. ultralytics):
- предсказания фильтруются по conf (рабочая точка 0.25);
- матчинг предсказаний к GT ЖАДНО по IoU (порог 0.5), БЕЗ учёта класса — чтобы
  увидеть межклассовую путаницу;
- совпавшая пара -> CM[gt_класс, pred_класс];
- непокрытый GT -> CM[gt_класс, «фон»]  (пропуск / false negative);
- лишнее предсказание -> CM[«фон», pred_класс]  (ложное срабатывание / false positive).

Строит тепловую карту (счётчики + нормировка по строкам = recall-профиль) и сохраняет
сырую матрицу в results/metrics/confusion_<model>.json.

Запуск (в контейнере, после обучения):
  ./run.sh python src/evaluation/confusion.py --model yolov8s
  ./run.sh python src/evaluation/confusion.py --model faster_rcnn --conf 0.25
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from torchvision.ops import box_iou  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import CocoDetKitti  # noqa: E402
from src.dataset.kitti import KITTI_CLASSES  # noqa: E402
from src.evaluation.predictors import build_predictor  # noqa: E402
from src.utils.plotting import save_fig, set_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"
NC = len(KITTI_CLASSES)          # 8
BG = NC                          # индекс «фона» в матрице (последняя строка/столбец)


def gt_of(ds, iid):
    boxes = torch.tensor([[a["bbox"][0], a["bbox"][1],
                           a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                          for a in ds.anns[iid]]).reshape(-1, 4)
    labels = torch.tensor([a["category_id"] for a in ds.anns[iid]], dtype=torch.int64)
    return boxes, labels


def accumulate(cm, pboxes, plabels, pscores, gboxes, glabels, conf, iou_thr):
    """Обновить матрицу ошибок по одному изображению (жадный матчинг по IoU)."""
    keep = pscores >= conf
    pboxes, plabels = pboxes[keep], plabels[keep]
    ng, npred = len(gboxes), len(pboxes)

    if ng == 0:
        for pl in plabels:                      # всё лишнее -> ложные срабатывания
            cm[BG, int(pl)] += 1
        return
    if npred == 0:
        for gl in glabels:                      # всё пропущено
            cm[int(gl), BG] += 1
        return

    iou = box_iou(pboxes, gboxes)               # [npred, ng]
    matched_g, matched_p = set(), set()
    # кандидаты с IoU>=порога, разобранные по убыванию IoU (жадно, уникально)
    pairs = [(float(iou[p, g]), p, g)
             for p in range(npred) for g in range(ng) if iou[p, g] >= iou_thr]
    for _, p, g in sorted(pairs, key=lambda x: -x[0]):
        if p in matched_p or g in matched_g:
            continue
        matched_p.add(p); matched_g.add(g)
        cm[int(glabels[g]), int(plabels[p])] += 1
    for g in range(ng):                         # непокрытые GT -> пропуски
        if g not in matched_g:
            cm[int(glabels[g]), BG] += 1
    for p in range(npred):                      # лишние предсказания -> FP
        if p not in matched_p:
            cm[BG, int(plabels[p])] += 1


def plot(cm, model):
    labels = KITTI_CLASSES + ["фон"]
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, np.maximum(row_sum, 1))

    set_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, mat, title, fmt in [(a1, cm, "Счётчики", "d"),
                                (a2, norm, "Нормировка по строкам (recall-профиль)", ".2f")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(NC + 1)); ax.set_yticks(range(NC + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Предсказано"); ax.set_ylabel("Истинный класс (GT)")
        ax.set_title(title)
        ax.grid(False)
        thr = mat.max() * 0.5
        for i in range(NC + 1):
            for j in range(NC + 1):
                v = mat[i, j]
                if fmt == "d":
                    txt = f"{int(v)}"
                else:
                    txt = f"{v:.2f}"
                if (fmt == "d" and v > 0) or (fmt == ".2f" and v >= 0.01):
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                            color="white" if v > thr else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Матрица ошибок — {model} (IoU≥0.5, conf≥рабочая точка)",
                 y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"confusion_{model}")


def main():
    cfg = yaml.safe_load(CFG.read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s")
    ap.add_argument("--conf", type=float, default=cfg["eval"]["conf_thres"])
    ap.add_argument("--iou", type=float, default=cfg["eval"]["iou_thres"])
    args = ap.parse_args()

    device = "cuda"
    imgsz = cfg["data"]["img_size"]
    ann = ROOT / cfg["data"]["coco_ann"]
    ds = CocoDetKitti(ann / "instances_test.json", train=False)
    predict = build_predictor(args.model, device=device, imgsz=imgsz)

    cm = np.zeros((NC + 1, NC + 1), dtype=np.int64)
    print(f"== Confusion matrix {args.model} (conf≥{args.conf}, IoU≥{args.iou}) ==")
    for k, iid in enumerate(ds.ids):
        pb, pl, ps = predict(ds._path(ds.images[iid]))
        gb, gl = gt_of(ds, iid)
        accumulate(cm, pb, pl, ps, gb, gl, args.conf, args.iou)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(ds.ids)}")

    out = {"model": args.model, "conf": args.conf, "iou": args.iou,
           "labels": KITTI_CLASSES + ["background"], "matrix": cm.tolist()}
    (ROOT / "results" / "metrics" / f"confusion_{args.model}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    plot(cm, args.model)
    print(f"saved -> results/metrics/confusion_{args.model}.json + плот")


if __name__ == "__main__":
    main()
