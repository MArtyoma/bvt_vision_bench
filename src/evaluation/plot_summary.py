"""Сводные кросс-модельные графики для отчёта (по метрикам всех 5 моделей).

Строит рисунки, которых нет в per-model артефактах:
  1. summary_map        — рейтинг моделей по mAP@50 и mAP@50-95 (bar);
  2. summary_size       — mAP@50-95 по размерам объектов (small/medium/large);
  3. summary_speed_acc  — точность vs скорость (FPS), размер точки ∝ числу параметров;
  4. summary_perclass   — тепловая карта mAP@50-95 по 8 классам × 5 моделей.

Данные берутся из results/metrics/*.json (единый расчёт TorchMetrics) и
results/metrics/speed_bench.json. Стиль — общий модуль src.utils.plotting.

Запуск:  ./run.sh python src/evaluation/plot_summary.py
(GPU не нужен — только чтение JSON; можно и вне контейнера.)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.plotting import save_fig, set_style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"

# порядок = по убыванию mAP@50-95 (итоговый рейтинг); подписи и цвета — единые по отчёту
MODELS = ["yolov8s", "faster_rcnn", "retinanet", "detr", "ssdlite"]
DISPLAY = {
    "yolov8s": "YOLOv8s",
    "faster_rcnn": "Faster R-CNN",
    "retinanet": "RetinaNet",
    "detr": "DETR",
    "ssdlite": "SSDlite",
}
MCOLOR = {
    "yolov8s": "#2a7fff",      # синий (baseline)
    "faster_rcnn": "#ff7f2a",  # оранжевый
    "retinanet": "#2ca02c",    # зелёный
    "detr": "#9467bd",         # фиолетовый
    "ssdlite": "#8c8c8c",      # серый
}
CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting",
           "Cyclist", "Tram", "Misc"]
CLASS_RU = ["Car", "Van", "Truck", "Pedestr.", "Pers.sit.", "Cyclist", "Tram", "Misc"]


def load():
    data = {}
    for m in MODELS:
        data[m] = json.loads((METRICS / f"{m}.json").read_text())
    speed = json.loads((METRICS / "speed_bench.json").read_text())["models"]
    return data, speed


def fig_map(data):
    """Рейтинг по mAP@50 и mAP@50-95 (сгруппированные столбцы)."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(MODELS))
    w = 0.38
    m50 = [data[m]["metrics"]["mAP50"] for m in MODELS]
    m5095 = [data[m]["metrics"]["mAP50-95"] for m in MODELS]

    b1 = ax.bar(x - w / 2, m50, w, label="mAP@50", color="#2a7fff")
    b2 = ax.bar(x + w / 2, m5095, w, label="mAP@50-95", color="#1f3d7a")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.3f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in MODELS])
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1.0)
    ax.set_title("Точность детекции на тесте KITTI (единый расчёт TorchMetrics)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_fig(fig, "summary_map")
    plt.close(fig)


def fig_size(data):
    """mAP@50-95 в разрезе размеров объектов (small/medium/large)."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    buckets = [("mAP_small", "мелкие (<32²)"),
               ("mAP_medium", "средние"),
               ("mAP_large", "крупные (>96²)")]
    x = np.arange(len(buckets))
    w = 0.16
    for i, m in enumerate(MODELS):
        vals = [data[m]["metrics"][k] for k, _ in buckets]
        off = (i - (len(MODELS) - 1) / 2) * w
        ax.bar(x + off, vals, w, label=DISPLAY[m], color=MCOLOR[m])
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in buckets])
    ax.set_ylabel("mAP@50-95")
    ax.set_ylim(0, 0.85)
    ax.set_title("Качество по размеру объектов: где выигрывает двухстадийность")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save_fig(fig, "summary_size")
    plt.close(fig)


def fig_speed_acc(data, speed):
    """Точность (mAP@50-95) vs скорость (FPS); площадь точки ∝ числу параметров."""
    set_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    # индивидуальные смещения подписей, чтобы соседние пузыри не сталкивались
    annot = {                       # (dx, dy, ha, va)
        "yolov8s": (-10, 10, "right", "bottom"),
        "faster_rcnn": (-8, 12, "right", "bottom"),
        "retinanet": (10, -14, "left", "top"),
        "detr": (-8, 12, "right", "bottom"),
        "ssdlite": (8, 8, "left", "bottom"),
    }
    for m in MODELS:
        fps = speed[m]["fps"]
        acc = data[m]["metrics"]["mAP50-95"]
        params = data[m]["params_M"]
        ax.scatter(fps, acc, s=params * 22, color=MCOLOR[m], alpha=0.75,
                   edgecolor="white", linewidth=1.2, zorder=3)
        dx, dy, ha, va = annot[m]
        ax.annotate(f"{DISPLAY[m]}\n{params:.1f}M",
                    (fps, acc), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlim(24, 620)
    ax.set_xlabel("Скорость инференса, FPS (batch=1, fp16, лог. шкала)")
    ax.set_ylabel("mAP@50-95 (test)")
    ax.set_ylim(0.2, 0.78)
    ax.set_title("Компромисс «точность — скорость» (площадь ∝ числу параметров)")
    fig.tight_layout()
    save_fig(fig, "summary_speed_acc")
    plt.close(fig)


def fig_perclass(data):
    """Тепловая карта mAP@50-95: 5 моделей × 8 классов KITTI."""
    set_style()
    M = np.array([[data[m]["per_class"][c]["mAP50-95"] for c in CLASSES] for m in MODELS])
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=0.85, aspect="auto")
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASS_RU, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels([DISPLAY[m] for m in MODELS])
    for i in range(len(MODELS)):
        for j in range(len(CLASSES)):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v < 0.45 else "black", fontsize=8)
    ax.set_title("mAP@50-95 по классам KITTI (столбцы) и моделям (строки)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("mAP@50-95")
    ax.grid(False)
    fig.tight_layout()
    save_fig(fig, "summary_perclass")
    plt.close(fig)


def main():
    data, speed = load()
    fig_map(data)
    fig_size(data)
    fig_speed_acc(data, speed)
    fig_perclass(data)
    print("\nсводные графики построены: summary_{map,size,speed_acc,perclass}")


if __name__ == "__main__":
    main()
