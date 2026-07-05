"""Кривые функции потерь при обучении всех 5 моделей -> results/plots/summary_loss.

Источники (те же, что у plot_convergence.py):
- torchvision (faster_rcnn / retinanet / ssdlite) и DETR: строки
  "эпоха N [i/M] loss=X" в results/logs/<name>_train.log -> средний train loss
  по эпохе;
- YOLOv8s: results/logs/yolov8s/results.csv -> суммарный train/val loss
  (box + cls + dfl).

Масштабы потерь между фреймворками несравнимы (разные функции), поэтому каждая
модель рисуется на своей панели.

Запуск: python src/evaluation/plot_losses.py
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.plot_summary import DISPLAY, MCOLOR, MODELS  # noqa: E402
from src.utils.plotting import save_fig, set_style  # noqa: E402

LOGS = ROOT / "results" / "logs"
RE_ITER = re.compile(r"эпоха\s+(\d+)\s+\[\s*\d+/\s*\d+\]\s+loss=([\d.]+)")


def loss_from_log(path):
    """Средний train loss по эпохам из лога обучения."""
    sums, counts = {}, {}
    for line in path.read_text(errors="ignore").splitlines():
        m = RE_ITER.search(line)
        if m:
            ep, val = int(m.group(1)), float(m.group(2))
            sums[ep] = sums.get(ep, 0.0) + val
            counts[ep] = counts.get(ep, 0) + 1
    epochs = sorted(sums)
    return epochs, [sums[e] / counts[e] for e in epochs]


def loss_from_csv(path):
    """Суммарный train и val loss YOLO (box + cls + dfl) из results.csv."""
    ep, tr, vl = [], [], []
    with path.open() as f:
        for row in csv.DictReader(f):
            ep.append(int(row["epoch"]))
            tr.append(float(row["train/box_loss"]) + float(row["train/cls_loss"])
                      + float(row["train/dfl_loss"]))
            vl.append(float(row["val/box_loss"]) + float(row["val/cls_loss"])
                      + float(row["val/dfl_loss"]))
    return ep, tr, vl


def main():
    set_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    axes = axes.ravel()

    for ax, name in zip(axes, MODELS):
        c = MCOLOR[name]
        if name == "yolov8s":
            ep, tr, vl = loss_from_csv(LOGS / "yolov8s" / "results.csv")
            ax.plot(ep, tr, color=c, label="train")
            ax.plot(ep, vl, color=c, ls="--", alpha=0.75, label="val")
        else:
            ep, tr = loss_from_log(LOGS / f"{name}_train.log")
            ax.plot(ep, tr, color=c, label="train")
        ax.set_title(DISPLAY[name])
        ax.set_xlabel("эпоха")
        ax.set_ylabel("loss")
        ax.legend()

    axes[-1].axis("off")
    fig.suptitle("Кривые функции потерь при обучении", y=1.0, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "summary_loss")


if __name__ == "__main__":
    main()
