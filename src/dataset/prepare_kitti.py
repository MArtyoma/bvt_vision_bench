"""Подготовка KITTI: parse -> очистка -> split (train/val/test) -> YOLO + COCO.

НЕ копирует изображения (~12 ГБ): создаёт симлинки в data/processed/kitti/images/,
YOLO-метки в labels/, списки train/val/test.txt, kitti.yaml (для ultralytics) и
COCO-JSON в annotations/ (для torchvision/DETR и единого расчёта mAP).

Запуск:  ./run.sh python src/dataset/prepare_kitti.py
"""
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.kitti import KITTI_CLASSES, clamp_box, parse_label_file, to_yolo  # noqa: E402

RAW = Path("data/raw/kitti/training")
OUT = Path("data/processed/kitti")
SEED = 42
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def write_yaml():
    lines = [
        "# Автогенерировано src/dataset/prepare_kitti.py",
        f"path: {OUT.resolve()}",
        "train: train.txt",
        "val: val.txt",
        "test: test.txt",
        "names:",
    ]
    lines += [f"  {i}: {c}" for i, c in enumerate(KITTI_CLASSES)]
    (OUT / "kitti.yaml").write_text("\n".join(lines) + "\n")


def main():
    img_dir, lbl_dir = RAW / "image_2", RAW / "label_2"
    ids = sorted(p.stem for p in img_dir.glob("*.png"))
    if not ids:
        sys.exit("Нет изображений в data/raw/kitti — сначала: bash src/dataset/download_kitti.sh")

    random.seed(SEED)
    random.shuffle(ids)
    n, n_tr = len(ids), int(len(ids) * SPLITS["train"])
    n_val = int(len(ids) * SPLITS["val"])
    split_ids = {
        "train": ids[:n_tr],
        "val": ids[n_tr:n_tr + n_val],
        "test": ids[n_tr + n_val:],
    }

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / "annotations").mkdir(parents=True, exist_ok=True)
    categories = [{"id": i, "name": c} for i, c in enumerate(KITTI_CLASSES)]

    dropped = 0
    for split, sids in split_ids.items():
        coco = {"images": [], "annotations": [], "categories": categories}
        ann_id, list_lines = 1, []
        for img_id, sid in enumerate(sids):
            src_img = (img_dir / f"{sid}.png").resolve()
            with Image.open(src_img) as im:
                W, H = im.size

            # симлинк изображения (без копирования 12 ГБ)
            link = OUT / "images" / f"{sid}.png"
            if not link.exists():
                link.symlink_to(src_img)
            # ВАЖНО: абсолютный путь симлинка БЕЗ разворачивания (os.path.abspath
            # не следует по симлинку, в отличие от Path.resolve). Иначе путь уходит
            # в data/raw/.../image_2, где ultralytics не может вывести путь к меткам
            # (замена /images/ -> /labels/ ломается) и считает всё «фоном» → mAP=0.
            link_abs = os.path.abspath(link)
            list_lines.append(link_abs)

            # очистка боксов + запись обоих форматов
            yolo_lines = []
            coco["images"].append({"id": img_id, "file_name": link_abs,
                                   "width": W, "height": H})
            for raw_box in parse_label_file(lbl_dir / f"{sid}.txt"):
                box = clamp_box(raw_box, W, H)
                if box is None:
                    dropped += 1
                    continue
                cid, cx, cy, w, h = to_yolo(box, W, H)
                yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": box.cls_id,
                    "bbox": [box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1],
                    "area": (box.x2 - box.x1) * (box.y2 - box.y1), "iscrowd": 0,
                })
                ann_id += 1
            (OUT / "labels" / f"{sid}.txt").write_text("\n".join(yolo_lines))

        (OUT / f"{split}.txt").write_text("\n".join(list_lines) + "\n")
        (OUT / "annotations" / f"instances_{split}.json").write_text(json.dumps(coco))
        print(f"{split:5s}: {len(sids):5d} изображений, {ann_id - 1:6d} объектов")

    write_yaml()
    print(f"Отброшено вырожденных боксов при очистке: {dropped}")
    print(f"Готово. YOLO: {OUT}/kitti.yaml | COCO: {OUT}/annotations/instances_*.json")


if __name__ == "__main__":
    main()
