"""Единый стиль графиков для отчёта (LaTeX).

Все рисунки строятся через set_style() + save_fig(), чтобы выглядеть одинаково
«по-научному». save_fig сохраняет в results/plots/ и PDF (вектор для LaTeX),
и PNG (300 DPI для предпросмотра). Шрифт DejaVu Sans — поддерживает кириллицу.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # без дисплея (контейнер)
import matplotlib.pyplot as plt  # noqa: E402

PLOTS_DIR = Path("results/plots")

# Единая палитра проекта
COLORS = {
    "primary": "#2a7fff",
    "primary_dark": "#1f5fd0",
    "muted": "#b0b0b0",
    "accent": "#ff7f2a",
}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def save_fig(fig, name, plots_dir=PLOTS_DIR):
    """Сохранить фигуру как PDF (вектор) и PNG (растр) в results/plots/."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(plots_dir / f"{name}.{ext}")
    print(f"saved: {plots_dir}/{name}.pdf (+ .png)")
