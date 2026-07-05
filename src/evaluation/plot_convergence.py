"""Кривые сходимости всех 5 моделей на одной оси (val mAP по эпохам).

Наглядно показывает сюжет «медленная сходимость DETR»: у DETR val-mAP к концу
fine-tune (40 эпох) всё ещё растёт и не выходит на плато, тогда как свёрточные
модели насыщаются. Данные берутся из журналов обучения:
  - YOLOv8s        — results.csv (ultralytics, val каждую эпоху);
  - torchvision/DETR — *_train.log (строки "val: mAP@50=.. mAP@50-95=.."), каждые 5 эпох.

Запуск:  ./run.sh python src/evaluation/plot_convergence.py   (GPU не нужен)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.plotting import save_fig, set_style          # noqa: E402
from src.evaluation.plot_summary import DISPLAY, MCOLOR       # noqa: E402

import matplotlib.pyplot as plt                               # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "logs"

# журнал (или results.csv) для каждой модели + маркер линии
LOG = {
    "yolov8s": LOGS / "yolov8s" / "results.csv",
    "faster_rcnn": LOGS / "faster_rcnn_train.log",
    "retinanet": LOGS / "retinanet_train.log",
    "detr": LOGS / "detr_train.log",
    "ssdlite": LOGS / "ssdlite_train.log",
}
MARKER = {"yolov8s": "o", "faster_rcnn": "s", "retinanet": "^", "detr": "D", "ssdlite": "v"}
ORDER = ["yolov8s", "faster_rcnn", "retinanet", "detr", "ssdlite"]


def curve_from_log(path):
    """(epochs, mAP50, mAP50-95) из текстового журнала torchvision/DETR."""
    epochs, m50, m5095 = [], [], []
    cur = None
    for line in path.read_text().splitlines():
        e = re.search(r"эпоха\s+(\d+):", line)
        if e:
            cur = int(e.group(1))
        v = re.search(r"val: mAP@50=([\d.]+) mAP@50-95=([\d.]+)", line)
        if v and cur is not None:
            epochs.append(cur)
            m50.append(float(v.group(1)))
            m5095.append(float(v.group(2)))
    return epochs, m50, m5095


def curve_from_csv(path):
    """(epochs, mAP50, mAP50-95) из ultralytics results.csv (val каждую эпоху)."""
    lines = path.read_text().splitlines()
    h = lines[0].split(",")
    ie, i50, i5095 = (h.index("epoch"), h.index("metrics/mAP50(B)"),
                      h.index("metrics/mAP50-95(B)"))
    epochs, m50, m5095 = [], [], []
    for row in lines[1:]:
        if not row.strip():
            continue
        c = row.split(",")
        epochs.append(int(float(c[ie])))
        m50.append(float(c[i50]))
        m5095.append(float(c[i5095]))
    return epochs, m50, m5095


def load_curves():
    out = {}
    for m, p in LOG.items():
        out[m] = curve_from_csv(p) if p.suffix == ".csv" else curve_from_log(p)
    return out


def main():
    curves = load_curves()
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    for m in ORDER:
        ep, m50, m5095 = curves[m]
        ax1.plot(ep, m5095, marker=MARKER[m], color=MCOLOR[m], label=DISPLAY[m],
                 linewidth=1.8, markersize=5)
        ax2.plot(ep, m50, marker=MARKER[m], color=MCOLOR[m], label=DISPLAY[m],
                 linewidth=1.8, markersize=5)

    ax1.set_title("(а) mAP@50-95 на валидации")
    ax2.set_title("(б) mAP@50 на валидации")
    for ax in (ax1, ax2):
        ax.set_xlabel("эпоха")
        ax.set_ylabel("mAP")
        ax.set_xlim(0, 51)
    ax1.legend(loc="lower right", fontsize=9)

    fig.suptitle("Сходимость обучения: свёрточные модели насыщаются, "
                 "DETR продолжает расти", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "summary_convergence")
    plt.close(fig)
    print("построено: summary_convergence")


if __name__ == "__main__":
    main()
