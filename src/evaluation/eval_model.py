"""Единая пере-оценка готовой модели через наш DetectionEvaluator.

Зачем: чтобы ВСЕ 5 моделей (YOLO + torchvision + DETR) считались одной и той же
реализацией mAP (TorchMetrics) на одном test-сплите и получали одинаковую разбивку
по размеру объектов (mAP_small/medium/large). Это и есть «честный единый расчёт».

Берёт сохранённые веса best.pt, прогоняет на test, обновляет results/metrics/<name>.json
(поля metrics + per_class), сохраняя метаданные обучения (epochs, train_time, params).

Запуск (в контейнере):
  ./run.sh python src/evaluation/eval_model.py --model ssdlite
  ./run.sh python src/evaluation/eval_model.py --model yolov8s
  ./run.sh python src/evaluation/eval_model.py --model faster_rcnn --weights results/logs/faster_rcnn/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import NUM_CLASSES_BG, CocoDetKitti, collate  # noqa: E402
from src.evaluation.metrics import DetectionEvaluator  # noqa: E402
from src.models.registry import TORCHVISION_MODELS, build_torchvision  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"


def load_cfg():
    return yaml.safe_load(CFG.read_text())


@torch.no_grad()
def eval_torchvision(name, weights, ann, batch, nw, device, conf, iou):
    test_ds = CocoDetKitti(ann / "instances_test.json", train=False)
    test_dl = DataLoader(test_ds, batch_size=batch, shuffle=False,
                         num_workers=nw, collate_fn=collate, pin_memory=True)
    model = build_torchvision(name, NUM_CLASSES_BG).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    ev = DetectionEvaluator(conf_thres=conf, iou_thres=iou)
    for imgs, targets in test_dl:
        imgs = [im.to(device) for im in imgs]
        with torch.autocast("cuda"):
            preds = model(imgs)
        ev.update(preds, targets)
    n_params = sum(p.numel() for p in model.parameters())
    return ev.compute(), n_params


@torch.no_grad()
def eval_yolo(name, weights, ann, device, conf, iou, imgsz):
    from ultralytics import YOLO
    # GT берём из того же COCO-test (метки 1..8), предсказания YOLO конвертим +1
    test_ds = CocoDetKitti(ann / "instances_test.json", train=False)
    model = YOLO(str(weights))
    ev = DetectionEvaluator(conf_thres=conf, iou_thres=iou)
    for idx in range(len(test_ds)):
        img_id = test_ds.ids[idx]
        path = test_ds._path(test_ds.images[img_id])
        gb = [[a["bbox"][0], a["bbox"][1],
               a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
              for a in test_ds.anns[img_id]]
        target = {"boxes": torch.tensor(gb, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor([a["category_id"] + 1 for a in test_ds.anns[img_id]],
                                         dtype=torch.int64)}
        # низкий conf на инференсе -> полный PR-curve для mAP (порог 0.25 применит матчер P/R)
        r = model.predict(path, conf=0.001, iou=0.7, imgsz=imgsz,
                          device=device, verbose=False)[0]
        b = r.boxes
        pred = {"boxes": b.xyxy.cpu().float(),
                "scores": b.conf.cpu().float(),
                "labels": b.cls.cpu().to(torch.int64) + 1}   # KITTI 0..7 -> 1..8
        ev.update([pred], [target])
    n_params = sum(p.numel() for p in model.model.parameters())
    return ev.compute(), n_params


def default_weights(name):
    if name in TORCHVISION_MODELS:
        return ROOT / "results" / "logs" / name / "best.pt"
    return ROOT / "results" / "logs" / name / "weights" / "best.pt"   # ultralytics


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="имя модели (yolov8s | faster_rcnn | retinanet | ssdlite | ...)")
    ap.add_argument("--weights", default=None, help="путь к best.pt (по умолчанию — из results/logs)")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = "cuda"
    ann = ROOT / cfg["data"]["coco_ann"]
    conf, iou = cfg["eval"]["conf_thres"], cfg["eval"]["iou_thres"]
    nw = cfg["train"]["workers"]
    imgsz = cfg["data"]["img_size"]
    weights = Path(args.weights) if args.weights else default_weights(args.model)
    if not weights.exists():
        sys.exit(f"Не найдены веса: {weights}")

    is_tv = args.model in TORCHVISION_MODELS
    print(f"== Единая пере-оценка {args.model} ({'torchvision' if is_tv else 'ultralytics'}) ==")
    print(f"веса: {weights}")

    if is_tv:
        res, n_params = eval_torchvision(args.model, weights, ann, args.batch, nw, device, conf, iou)
    else:
        res, n_params = eval_yolo(args.model, weights, ann, device, conf, iou, imgsz)

    # обновляем существующий JSON (сохраняя метаданные обучения), помечаем способ расчёта
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    jpath = metrics_dir / f"{args.model}.json"
    out = json.loads(jpath.read_text()) if jpath.exists() else {"model": args.model}
    out["metrics"] = res["metrics"]
    out["per_class"] = res["per_class"]
    out["params_M"] = round(n_params / 1e6, 2)
    out["eval"] = "unified (TorchMetrics, единый расчёт для всех моделей)"
    jpath.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("\n== Метрики (единый расчёт, test) ==")
    for k, v in out["metrics"].items():
        print(f"  {k:12s}: {v}")
    print(f"metrics -> results/metrics/{args.model}.json")


if __name__ == "__main__":
    main()
