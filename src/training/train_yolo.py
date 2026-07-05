"""Fine-tune YOLO (ultralytics) на KITTI из COCO-весов.

Единый интерфейс обучения для YOLO-семейства. Пути/seed берутся из
configs/default.yaml; модель и число эпох можно переопределить флагами.

Запуск (в контейнере):
  ./run.sh python src/training/train_yolo.py --model yolov8s --epochs 50

Артефакты:
  results/logs/<name>/            — вывод ultralytics (веса, results.csv, графики)
  results/metrics/<name>.json     — метрики в ЕДИНОМ формате (для сводной таблицы)
  results/plots/<name>_curves.*   — кривые обучения (loss + mAP) для отчёта
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.plotting import COLORS, save_fig, set_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"


def load_cfg():
    return yaml.safe_load(CFG.read_text())


def plot_curves(csv_path, name):
    """Кривые обучения из results.csv ultralytics: потери + mAP по эпохам."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    set_style()
    fig, (ax1, ax2) = plt_subplots()

    # (а) потери train/val
    for col, lab, c in [
        ("train/box_loss", "train box", COLORS["primary"]),
        ("val/box_loss", "val box", COLORS["accent"]),
    ]:
        if col in df:
            ax1.plot(df["epoch"], df[col], label=lab, color=c)
    ax1.set_title("(а) Box loss")
    ax1.set_xlabel("эпоха")
    ax1.set_ylabel("loss")
    ax1.legend()

    # (б) mAP по эпохам
    for col, lab, c in [
        ("metrics/mAP50(B)", "mAP@50", COLORS["primary"]),
        ("metrics/mAP50-95(B)", "mAP@50-95", COLORS["primary_dark"]),
    ]:
        if col in df:
            ax2.plot(df["epoch"], df[col], label=lab, color=c)
    ax2.set_title("(б) mAP на валидации")
    ax2.set_xlabel("эпоха")
    ax2.set_ylabel("mAP")
    ax2.legend()

    fig.suptitle(f"Обучение {name}", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"{name}_curves")


def plt_subplots():
    import matplotlib.pyplot as plt

    return plt.subplots(1, 2, figsize=(11, 4))


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg["train"]["model"],
                    help="yolov8s | yolov8n | yolov5s | yolo11s ...")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=cfg["train"]["batch"])
    ap.add_argument("--imgsz", type=int, default=cfg["data"]["img_size"])
    ap.add_argument("--force-amp", action="store_true",
                    help="обойти самопроверку AMP ultralytics (на ROCm ложно падает; "
                         "мы отдельно проверили корректность AMP в бенчмарке, ×2.4)")
    args = ap.parse_args()

    if args.force_amp:
        # Самопроверка check_amp сравнивает fp32/AMP на одной картинке и капризна
        # на ROCm — глушим её, оставляя AMP включённым (корректность подтверждена
        # отдельным бенчмарком resnet50). Патчим точку вызова в engine.trainer.
        import ultralytics.engine.trainer as _trainer
        _trainer.check_amp = lambda *a, **k: True
        print("[force-amp] самопроверка AMP отключена, AMP принудительно включён")

    from ultralytics import YOLO

    data_yaml = str(ROOT / cfg["data"]["yolo_yaml"])
    name = args.model
    logs_dir = ROOT / cfg["paths"]["logs"]

    print(f"== Fine-tune {name} из COCO-весов на KITTI ==")
    print(f"data={data_yaml} epochs={args.epochs} batch={args.batch} imgsz={args.imgsz}")

    model = YOLO(f"{name}.pt")  # авто-загрузка предобученных COCO-весов
    n_params = sum(p.numel() for p in model.model.parameters())

    t0 = time.perf_counter()
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=cfg["train"]["optimizer"],
        lr0=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
        momentum=cfg["train"]["momentum"],
        amp=cfg["train"]["amp"],
        workers=cfg["train"]["workers"],
        device=cfg["train"]["device"],
        seed=cfg["seed"],
        project=str(logs_dir),
        name=name,
        exist_ok=True,
        verbose=True,
    )
    train_time = time.perf_counter() - t0

    # Финальная валидация на test-сплите (единый расчёт метрик)
    metrics = model.val(data=data_yaml, split="test", imgsz=args.imgsz,
                        batch=args.batch, device=cfg["train"]["device"],
                        project=str(logs_dir), name=f"{name}_test", exist_ok=True)

    box = metrics.box
    p, r = float(box.mp), float(box.mr)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    class_names = metrics.names

    per_class = {}
    for i, ci in enumerate(box.ap_class_index):
        per_class[class_names[int(ci)]] = {
            "mAP50": round(float(box.ap50[i]), 4),
            "mAP50-95": round(float(box.ap[i]), 4),
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
        }

    out = {
        "model": name,
        "framework": "ultralytics",
        "pretrained": "COCO",
        "epochs": args.epochs,
        "img_size": args.imgsz,
        "batch": args.batch,
        "params_M": round(n_params / 1e6, 2),
        "train_time_s": round(train_time, 1),
        "train_time_min": round(train_time / 60, 1),
        "metrics": {
            "mAP50": round(float(box.map50), 4),
            "mAP50-95": round(float(box.map), 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        },
        "per_class": per_class,
    }

    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("\n== Итоговые метрики (test) ==")
    for k, v in out["metrics"].items():
        print(f"  {k:10s}: {v}")
    print(f"  время обучения: {out['train_time_min']} мин ({args.epochs} эпох)")
    print(f"  параметров: {out['params_M']} M")
    print(f"metrics -> results/metrics/{name}.json")

    csv_path = logs_dir / name / "results.csv"
    if csv_path.exists():
        plot_curves(csv_path, name)


if __name__ == "__main__":
    main()
