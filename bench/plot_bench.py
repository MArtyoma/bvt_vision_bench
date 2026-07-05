"""Графики бенчмарков железа (Strix Halo) для отчёта.

Данные: results/bench_results.json (измерено). Вывод: results/plots/hardware_benchmarks.{pdf,png}.
Запуск:  ./run.sh python bench/plot_bench.py
"""
import json
import sys
from pathlib import Path

# корень проекта в путь, чтобы найти src.utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
from src.utils.plotting import set_style, save_fig, COLORS  # noqa: E402


def main():
    set_style()
    data = json.loads(Path("results/bench_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # (а) ResNet-50: FP32 vs AMP — иллюстрация выигрыша mixed precision
    r = data["resnet50"]
    labels_a = ["FP32\nbs=64", "AMP\nbs=64", "AMP\nbs=256"]
    vals_a = [r["fp32_bs64"], r["amp_bs64"], r["amp_bs256"]]
    colors_a = [COLORS["muted"], COLORS["primary"], COLORS["primary_dark"]]
    bars = ax1.bar(labels_a, vals_a, color=colors_a)
    ax1.bar_label(bars, fmt="%.0f", padding=3)
    ax1.set_ylabel("Пропускная способность, изобр/с")
    ax1.set_title("(а) ResNet-50, обучение")
    ax1.set_ylim(0, max(vals_a) * 1.18)
    speedup = r["amp_bs64"] / r["fp32_bs64"]
    ax1.annotate(f"AMP: ×{speedup:.1f}", xy=(1, r["amp_bs64"]),
                 xytext=(0.15, r["amp_bs64"] * 1.05),
                 fontsize=10, color=COLORS["primary_dark"], fontweight="bold")

    # (б) Детекторы: пропускная способность обучения
    dets = sorted(data["detectors"], key=lambda x: x["img_s"])
    names = [f"{d['name']}\n({d['img_size']}px, bs{d['batch']})" for d in dets]
    vals_b = [d["img_s"] for d in dets]
    bars2 = ax2.barh(names, vals_b, color=COLORS["primary"])
    ax2.bar_label(bars2, fmt="%.1f", padding=3)
    ax2.set_xlabel("Пропускная способность обучения, изобр/с")
    ax2.set_title("(б) Детекторы (torchvision, AMP)")
    ax2.set_xlim(0, max(vals_b) * 1.15)

    fig.suptitle("Производительность обучения на AMD Radeon 8060S (Strix Halo, ROCm)",
                 fontsize=13, y=1.03)
    fig.tight_layout()
    save_fig(fig, "hardware_benchmarks")


if __name__ == "__main__":
    main()
