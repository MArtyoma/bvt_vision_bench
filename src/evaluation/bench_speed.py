"""Единый бенчмарк скорости инференса (latency / FPS) для всех 5 моделей.

Зачем: точность (mAP) — только одна ось. Для прикладной задачи (детекция для
беспилотных авто / ADAS) критична скорость покадровой обработки. Этот модуль меряет
латентность форвард-прохода КАЖДОЙ модели в едином честном протоколе и даёт FPS —
чтобы построить trade-off «точность ↔ скорость ↔ размер».

Протокол (одинаков для всех, чтобы сравнение было корректным):
- batch = 1 (реалистичный real-time сценарий: один кадр за раз);
- прогрев (warmup) — исключает разовую инициализацию ядер/кэшей;
- torch.cuda.synchronize() вокруг каждого замера (GPU выполняет асинхронно —
  без синхронизации время замеряется неверно);
- fp16 для всех: autocast (torchvision/DETR) и half=True (YOLO) — одинаковая
  точность вычислений;
- одни и те же N тестовых изображений;
- каждая модель — на своём НАТИВНОМ входном разрешении (это часть её профиля
  скорости: YOLO 640, SSDlite 320, Faster R-CNN/RetinaNet/DETR — короткая сторона 800).

Меряется ФОРВАРД-ПРОХОД модели (ядро инференса). Дисковая загрузка и препроцессинг
исключены (это I/O/CPU, зависят от реализации); пост-обработка/NMS не входит в замер —
изолируем архитектурную стоимость вычислений, как принято в статьях по детекции.

Запуск (в контейнере):
  ./run.sh python src/evaluation/bench_speed.py                 # все модели, у кого есть веса
  ./run.sh python src/evaluation/bench_speed.py --model detr    # одна модель
  ./run.sh python src/evaluation/bench_speed.py --n 300 --warmup 30
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import NUM_CLASSES_BG, CocoDetKitti  # noqa: E402
from src.dataset.kitti import KITTI_CLASSES  # noqa: E402
from src.models.registry import TORCHVISION_MODELS, build_torchvision  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"
CKPT = "facebook/detr-resnet-50"

# все модели сравнения + их нативное входное разрешение (короткая сторона / квадрат)
ALL_MODELS = ["yolov8s", "faster_rcnn", "retinanet", "ssdlite", "detr"]
IMGSZ = {"yolov8s": 640, "ssdlite": 320, "faster_rcnn": 800, "retinanet": 800, "detr": 800}


def load_cfg():
    return yaml.safe_load(CFG.read_text())


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def default_weights(name):
    if name in TORCHVISION_MODELS:
        return ROOT / "results" / "logs" / name / "best.pt"
    if name == "detr":
        return ROOT / "results" / "logs" / "detr" / "best.pt"
    return ROOT / "results" / "logs" / name / "weights" / "best.pt"   # ultralytics


def _summ(times_ms):
    """Сводка по списку латентностей (мс)."""
    mean = statistics.mean(times_ms)
    return {
        "latency_ms_mean": round(mean, 2),
        "latency_ms_median": round(statistics.median(times_ms), 2),
        "latency_ms_std": round(statistics.pstdev(times_ms), 2) if len(times_ms) > 1 else 0.0,
        "fps": round(1000.0 / mean, 1),
        "n": len(times_ms),
    }


@torch.no_grad()
def bench_torchvision(name, weights, device, ds, idxs, warmup):
    model = build_torchvision(name, NUM_CLASSES_BG).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device))
    # предзагружаем тензоры на GPU (замеряем чистый форвард, без I/O)
    tensors = [ds[i][0].to(device) for i in idxs]
    for t in tensors[:warmup]:
        with torch.autocast("cuda"):
            model([t])
    _sync()
    times = []
    for t in tensors:
        _sync()
        t0 = time.perf_counter()
        with torch.autocast("cuda"):
            model([t])
        _sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


@torch.no_grad()
def bench_detr(weights, device, ds, idxs, warmup):
    from transformers import AutoImageProcessor, DetrForObjectDetection
    processor = AutoImageProcessor.from_pretrained(CKPT)
    id2label = {i: c for i, c in enumerate(KITTI_CLASSES)}
    label2id = {c: i for i, c in id2label.items()}
    model = DetrForObjectDetection.from_pretrained(
        CKPT, num_labels=len(KITTI_CLASSES), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()
    # препроцессим картинки в pixel_values заранее (замеряем форвард модели)
    pvs = []
    for i in idxs:
        pil = Image.open(ds._path(ds.images[ds.ids[i]])).convert("RGB")
        pv = processor(images=pil, return_tensors="pt")["pixel_values"].to(device)
        pvs.append(pv)
    for pv in pvs[:warmup]:
        with torch.autocast("cuda"):
            model(pixel_values=pv)
    _sync()
    times = []
    for pv in pvs:
        _sync()
        t0 = time.perf_counter()
        with torch.autocast("cuda"):
            model(pixel_values=pv)
        _sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def bench_yolo(weights, device, ds, idxs, warmup, imgsz):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    paths = [ds._path(ds.images[ds.ids[i]]) for i in idxs]
    # ultralytics сам меряет чистое inference-время (r.speed['inference'], мс, с GPU-sync)
    for p in paths[:warmup]:
        model.predict(p, imgsz=imgsz, device=device, half=True, verbose=False)
    times = []
    for p in paths:
        r = model.predict(p, imgsz=imgsz, device=device, half=True, verbose=False)[0]
        times.append(float(r.speed["inference"]))
    return times


def run_one(name, weights, device, ds, idxs, warmup):
    if name in TORCHVISION_MODELS:
        return bench_torchvision(name, weights, device, ds, idxs, warmup)
    if name == "detr":
        return bench_detr(weights, device, ds, idxs, warmup)
    return bench_yolo(weights, device, ds, idxs, warmup, IMGSZ[name])


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all",
                    help="all | yolov8s | faster_rcnn | retinanet | ssdlite | detr")
    ap.add_argument("--n", type=int, default=200, help="сколько тестовых изображений замерять")
    ap.add_argument("--warmup", type=int, default=20, help="прогревочных прогонов (не считаются)")
    args = ap.parse_args()

    device = "cuda"
    ann = ROOT / cfg["data"]["coco_ann"]
    ds = CocoDetKitti(ann / "instances_test.json", train=False)
    n = min(args.n, len(ds))
    idxs = list(range(n))          # детерминированное подмножество (первые n)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    models = ALL_MODELS if args.model == "all" else [args.model]
    print(f"== Бенчмарк скорости инференса (batch=1, fp16, {n} изобр., warmup={args.warmup}) ==")
    print(f"GPU: {gpu}\n")

    results = {}
    for name in models:
        w = default_weights(name)
        if not w.exists():
            print(f"  [пропуск] {name}: не найдены веса ({w}) — модель ещё не обучена?")
            continue
        print(f"  замеряю {name} (imgsz={IMGSZ[name]}) ...", flush=True)
        times = run_one(name, w, device, ds, idxs, args.warmup)
        s = _summ(times)
        s.update({"imgsz": IMGSZ[name], "precision": "fp16", "batch": 1, "gpu": gpu})
        results[name] = s

        # дописываем поле speed в общий JSON модели (для графиков trade-off)
        jpath = ROOT / "results" / "metrics" / f"{name}.json"
        if jpath.exists():
            out = json.loads(jpath.read_text())
            out["speed"] = s
            jpath.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    # сводный файл
    bench_dir = ROOT / "results" / "metrics"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "speed_bench.json").write_text(
        json.dumps({"gpu": gpu, "n": n, "warmup": args.warmup, "models": results},
                   ensure_ascii=False, indent=2))

    # печать таблицы
    print("\n== Результаты (отсортировано по FPS) ==")
    print(f"  {'модель':14s} {'imgsz':>6s} {'latency,мс':>12s} {'±std':>7s} {'FPS':>7s}")
    for name, s in sorted(results.items(), key=lambda kv: -kv[1]["fps"]):
        print(f"  {name:14s} {s['imgsz']:>6d} {s['latency_ms_mean']:>12.2f} "
              f"{s['latency_ms_std']:>7.2f} {s['fps']:>7.1f}")
    print(f"\nsaved -> results/metrics/speed_bench.json (+ поле speed в <model>.json)")


if __name__ == "__main__":
    main()
