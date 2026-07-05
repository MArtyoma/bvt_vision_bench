"""EDA датасета KITTI -> графики для отчёта (results/plots/) + текстовая сводка.

Работает по сырым меткам (data/raw/kitti/training), не требует prepare_kitti.
Запуск:  ./run.sh python src/dataset/eda_kitti.py
"""
import collections
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
from src.dataset.kitti import KITTI_CLASSES, parse_label_file  # noqa: E402
from src.utils.plotting import COLORS, save_fig, set_style  # noqa: E402

RAW = Path("data/raw/kitti/training")


def collect():
    lbl_dir = RAW / "label_2"
    files = sorted(lbl_dir.glob("*.txt"))
    if not files:
        sys.exit("Нет меток — сначала: bash src/dataset/download_kitti.sh")
    counts = collections.Counter()
    per_image, widths, heights = [], [], []
    for f in files:
        boxes = parse_label_file(f)
        per_image.append(len(boxes))
        for b in boxes:
            counts[KITTI_CLASSES[b.cls_id]] += 1
            widths.append(b.x2 - b.x1)
            heights.append(b.y2 - b.y1)
    return files, counts, np.array(per_image), np.array(widths), np.array(heights)


def plot_eda(counts, per_image, widths, heights, n_imgs):
    set_style()
    total = int(sum(counts.values()))
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (а) распределение классов (по убыванию)
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    names, vals = [k for k, _ in items], [v for _, v in items]
    bars = ax[0, 0].bar(names, vals, color=COLORS["primary"])
    ax[0, 0].bar_label(bars, fmt="%d", fontsize=8)
    ax[0, 0].set_title("(а) Распределение классов")
    ax[0, 0].set_ylabel("Число объектов")
    ax[0, 0].tick_params(axis="x", rotation=45)

    # (б) объектов на изображение
    ax[0, 1].hist(per_image, bins=range(0, int(per_image.max()) + 2), color=COLORS["primary"])
    ax[0, 1].set_title("(б) Объектов на изображение")
    ax[0, 1].set_xlabel("количество")
    ax[0, 1].set_ylabel("изображений")

    # (в) размер боксов sqrt(w*h)
    ax[1, 0].hist(np.sqrt(widths * heights), bins=50, color=COLORS["primary"])
    ax[1, 0].set_title("(в) Размер боксов, √(w·h), px")
    ax[1, 0].set_xlabel("px")
    ax[1, 0].set_ylabel("боксов")

    # (г) соотношение сторон w/h
    ar = np.clip(widths / np.clip(heights, 1e-3, None), 0, 5)
    ax[1, 1].hist(ar, bins=50, color=COLORS["primary"])
    ax[1, 1].set_title("(г) Соотношение сторон w/h")
    ax[1, 1].set_xlabel("w/h")
    ax[1, 1].set_ylabel("боксов")

    fig.suptitle(f"EDA KITTI — {n_imgs} изображений, {total} объектов", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "kitti_eda")


def plot_samples(files, n=6):
    set_style()
    img_dir = RAW / "image_2"
    palette = plt.colormaps["tab10"].colors
    fig, axes = plt.subplots(3, 2, figsize=(12, 7))
    for ax, f in zip(axes.ravel(), files[:n]):
        im = Image.open(img_dir / f"{f.stem}.png").convert("RGB")
        draw = ImageDraw.Draw(im)
        for b in parse_label_file(f):
            color = tuple(int(255 * c) for c in palette[b.cls_id % 10])
            draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=2)
        ax.imshow(im)
        ax.set_title(f.stem, fontsize=8)
        ax.axis("off")
    fig.suptitle("Примеры KITTI с разметкой (цвет = класс)", y=1.0, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "kitti_samples")


def main():
    files, counts, per_image, widths, heights = collect()
    total = int(sum(counts.values()))
    print(f"Изображений: {len(files)}, объектов: {total}")
    for c in KITTI_CLASSES:
        print(f"  {c:16s}: {counts[c]:6d}")
    print(f"Объектов на изображение: медиана {int(np.median(per_image))}, "
          f"макс {int(per_image.max())}")
    plot_eda(counts, per_image, widths, heights, len(files))
    plot_samples(files)


if __name__ == "__main__":
    main()
