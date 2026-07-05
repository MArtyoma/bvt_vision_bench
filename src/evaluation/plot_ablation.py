"""Графики ablation-исследования гиперпараметров (ТЗ §3.6/§3.7/§8.4).

Две фигуры:
  ablation_yolo       — YOLOv8s, 4 оси: разрешение / размер модели / оптимизатор / эпохи;
  ablation_retinanet  — RetinaNet, 3 оси: разрешение / learning rate / эпохи.

Все точки одной оси отличаются РОВНО одним гиперпараметром от опорной C0
(YOLO: imgsz640/SGD0.01/30ep; RetinaNet: 800/1333, SGD lr0.005, 30ep). Ось «эпохи» —
из val-кривой базового прогона (для YOLO — results.csv, для RetinaNet — *_train.log),
без дополнительного обучения.

Запуск:  ./run.sh python src/evaluation/plot_ablation.py   (GPU не нужен)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.plotting import COLORS, save_fig, set_style     # noqa: E402
from src.evaluation.plot_convergence import curve_from_log      # noqa: E402

import matplotlib.pyplot as plt                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
LOGS = ROOT / "results" / "logs"

BLUE, DARK = COLORS["primary"], COLORS["primary_dark"]
GREEN, GDARK = "#2ca02c", "#1f7a1f"
ACC = COLORS["accent"]


def _annot(ax, xs, ys, fmt="{:.3f}", dy=6):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), xytext=(0, dy),
                    textcoords="offset points", ha="center", fontsize=8)


# ---------------------------------------------------------------- YOLO -------
def yolo_figure():
    abl = json.loads((METRICS / "ablation.json").read_text())

    def axis(a):
        return [r for r in abl if r["axis"] == a]

    c0 = next(r for r in abl if r.get("model") == "yolov8s"
              and r.get("imgsz") == 640 and r.get("optimizer") == "SGD"
              and r.get("split") == "test")

    set_style()
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (a1, a2), (a3, a4) = axs

    # (а) разрешение входа
    r = sorted(axis("imgsz"), key=lambda x: x["imgsz"])
    xs = [p["imgsz"] for p in r]
    a1.plot(xs, [p["mAP50"] for p in r], "s-", color=BLUE, label="mAP@50")
    a1.plot(xs, [p["mAP50-95"] for p in r], "o-", color=DARK, label="mAP@50-95")
    _annot(a1, xs, [p["mAP50-95"] for p in r])
    a1.set_title("(а) Разрешение входа")
    a1.set_xlabel("imgsz, px")
    a1.set_ylabel("mAP")
    a1.set_xticks(xs)
    a1.legend(fontsize=9)

    # (б) размер модели: n / s(=C0) / m по числу параметров
    pts = sorted(axis("model") + [c0], key=lambda x: x["params_M"])
    xs = [p["params_M"] for p in pts]
    ys = [p["mAP50-95"] for p in pts]
    names = {"yolov8n": "n", "yolov8s": "s", "yolov8m": "m"}
    a2.plot(xs, ys, "o-", color=DARK)
    a2.plot(xs, [p["mAP50"] for p in pts], "s-", color=BLUE, alpha=0.6, label="mAP@50")
    for p in pts:
        a2.annotate(f"YOLOv8{names[p['model']]}", (p["params_M"], p["mAP50-95"]),
                    xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8)
    _annot(a2, xs, ys)
    a2.set_title("(б) Размер модели (n / s / m)")
    a2.set_xlabel("параметров, млн")
    a2.set_ylabel("mAP")
    a2.legend(fontsize=9)

    # (в) оптимизатор: SGD·0.01 (C0) / AdamW·1e-3 / AdamW·1e-4
    opt = [c0] + axis("optim")
    labels = ["SGD\n0.01", "AdamW\n1e-3", "AdamW\n1e-4"]
    order = ["SGD", "AdamW", "AdamW"]
    lrs = [0.01, 0.001, 0.0001]
    pts = []
    for o, lr in zip(order, lrs):
        pts.append(next(p for p in opt if p["optimizer"] == o and abs(p["lr0"] - lr) < 1e-9))
    x = range(len(pts))
    b1 = a3.bar([i - 0.2 for i in x], [p["mAP50"] for p in pts], 0.4, color=BLUE, label="mAP@50")
    b2 = a3.bar([i + 0.2 for i in x], [p["mAP50-95"] for p in pts], 0.4, color=DARK, label="mAP@50-95")
    for bars in (b1, b2):
        for rr in bars:
            a3.annotate(f"{rr.get_height():.3f}", (rr.get_x() + rr.get_width() / 2, rr.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    a3.set_title("(в) Оптимизатор")
    a3.set_xticks(list(x))
    a3.set_xticklabels(labels)
    a3.set_ylabel("mAP")
    a3.set_ylim(0, 1.0)
    a3.legend(fontsize=9)

    # (г) число эпох (val)
    ep = sorted(axis("epochs"), key=lambda x: x["epochs"])
    xs = [p["epochs"] for p in ep]
    a4.plot(xs, [p["mAP50"] for p in ep], "s-", color=BLUE, label="mAP@50")
    a4.plot(xs, [p["mAP50-95"] for p in ep], "o-", color=DARK, label="mAP@50-95")
    _annot(a4, xs, [p["mAP50-95"] for p in ep])
    a4.set_title("(г) Число эпох (валидация)")
    a4.set_xlabel("эпох")
    a4.set_ylabel("mAP")
    a4.set_xticks(xs)
    a4.legend(fontsize=9)

    fig.suptitle("Ablation гиперпараметров: YOLOv8s (опорная C0 = imgsz640 / SGD·0.01 / 30 эпох)",
                 y=1.01, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ablation_yolo")
    plt.close(fig)


# ------------------------------------------------------------ RetinaNet ------
def retina_figure():
    abl = json.loads((METRICS / "ablation_retinanet.json").read_text())
    res = abl["resolution"]["rows"]
    lr = abl["lr"]["rows"]
    ep_e, _, ep_m5095 = curve_from_log(LOGS / "retinanet_train.log")

    set_style()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # (а) разрешение: общий mAP + отдельно мелкие объекты
    xs = [r["min_size"] for r in res]
    a1.plot(xs, [r["mAP50-95"] for r in res], "o-", color=GDARK, label="все объекты")
    a1.plot(xs, [r["mAP_small"] for r in res], "^--", color=ACC, label="мелкие (<32²)")
    _annot(a1, xs, [r["mAP50-95"] for r in res])
    _annot(a1, xs, [r["mAP_small"] for r in res], dy=-14)
    a1.set_title("(а) Разрешение входа")
    a1.set_xlabel("короткая сторона (min_size), px")
    a1.set_ylabel("mAP@50-95")
    a1.set_xticks(xs)
    a1.set_ylim(0.40, 0.63)
    a1.legend(fontsize=9)

    # (б) learning rate (лог-ось X) — виден оптимум-«горка»
    xs = [r["lr"] for r in lr]
    ys = [r["mAP50-95"] for r in lr]
    a2.plot(xs, ys, "o-", color=GDARK)
    _annot(a2, xs, ys)
    a2.set_xscale("log")
    a2.set_title("(б) Learning rate (SGD)")
    a2.set_xlabel("lr (лог. шкала)")
    a2.set_ylabel("mAP@50-95")
    a2.minorticks_off()                      # убрать лог-подписи 2e-3/3e-3 (наезжали)
    a2.set_xticks(xs)
    a2.set_xticklabels([str(v) for v in xs])
    a2.set_xlim(min(xs) * 0.7, max(xs) * 1.3)

    # (в) число эпох (val, из журнала базового прогона)
    a3.plot(ep_e, ep_m5095, "o-", color=GDARK)
    a3.set_title("(в) Число эпох (валидация)")
    a3.set_xlabel("эпоха")
    a3.set_ylabel("mAP@50-95")
    a3.set_xticks(ep_e)

    fig.suptitle("Ablation гиперпараметров: RetinaNet-R50 (опорная C0 = 800/1333 / SGD·0.005 / 30 эпох)",
                 y=1.03, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ablation_retinanet")
    plt.close(fig)


def main():
    yolo_figure()
    retina_figure()
    print("построено: ablation_yolo, ablation_retinanet")


if __name__ == "__main__":
    main()
