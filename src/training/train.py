"""Единый fine-tune torchvision-детекторов на KITTI (COCO-формат).

Один цикл для faster_rcnn / retinanet / ssdlite: COCO-веса -> дообучение,
AMP (обязательно на этой машине), выбор лучшей эпохи по val mAP@50, финальная
оценка на TEST тем же единым модулем метрик, что и остальные не-YOLO модели.
Результат — тот же JSON-формат, что у train_yolo.py -> честная сводная таблица.

Запуск (в контейнере):
  ./run.sh python src/training/train.py --model faster_rcnn --epochs 30
  ./run.sh python src/training/train.py --model ssdlite --epochs 40 --batch 16
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.coco_det import NUM_CLASSES_BG, CocoDetKitti, collate  # noqa: E402
from src.evaluation.metrics import DetectionEvaluator  # noqa: E402
from src.models.registry import build_torchvision  # noqa: E402
from src.utils.plotting import COLORS, save_fig, set_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"


def load_cfg():
    return yaml.safe_load(CFG.read_text())


@torch.no_grad()
def evaluate(model, loader, device, conf, iou):
    model.eval()
    ev = DetectionEvaluator(conf_thres=conf, iou_thres=iou)
    for imgs, targets in loader:
        imgs = [im.to(device) for im in imgs]
        with torch.autocast("cuda"):
            preds = model(imgs)
        ev.update(preds, targets)
    return ev.compute()


def plot_curves(hist, name):
    set_style()
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(hist["epoch"], hist["train_loss"], color=COLORS["primary"], label="train loss")
    ax1.set_title("(а) Суммарный loss (train)")
    ax1.set_xlabel("эпоха")
    ax1.set_ylabel("loss")
    ax1.legend()

    if hist["val_epoch"]:
        ax2.plot(hist["val_epoch"], hist["val_map50"], "o-",
                 color=COLORS["primary"], label="mAP@50")
        ax2.plot(hist["val_epoch"], hist["val_map"], "s-",
                 color=COLORS["primary_dark"], label="mAP@50-95")
    ax2.set_title("(б) mAP на валидации")
    ax2.set_xlabel("эпоха")
    ax2.set_ylabel("mAP")
    ax2.legend()

    fig.suptitle(f"Обучение {name}", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"{name}_curves")


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="faster_rcnn | retinanet | ssdlite")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--val-interval", type=int, default=5,
                    help="как часто (в эпохах) оценивать val для выбора лучшей модели")
    ap.add_argument("--min-size", type=int, default=None,
                    help="переопределить короткую сторону входа (ablation по разрешению)")
    ap.add_argument("--max-size", type=int, default=None,
                    help="переопределить длинную сторону входа (для KITTI — связывающая)")
    ap.add_argument("--tag", default=None,
                    help="базовое имя выходных файлов (по умолчанию = --model); "
                         "для ablation, чтобы не перезаписывать базовые артефакты")
    args = ap.parse_args()
    tag = args.tag or args.model

    torch.manual_seed(cfg["seed"])
    device = "cuda"
    ann = ROOT / cfg["data"]["coco_ann"]
    conf, iou = cfg["eval"]["conf_thres"], cfg["eval"]["iou_thres"]

    train_ds = CocoDetKitti(ann / "instances_train.json", train=True)
    val_ds = CocoDetKitti(ann / "instances_val.json", train=False)
    test_ds = CocoDetKitti(ann / "instances_test.json", train=False)
    nw = cfg["train"]["workers"]
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=nw, collate_fn=collate, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=nw, collate_fn=collate, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                         num_workers=nw, collate_fn=collate, pin_memory=True)

    model = build_torchvision(args.model, NUM_CLASSES_BG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # ablation по разрешению: переопределяем нормировку размера входа во встроенном
    # трансформе детектора (GeneralizedRCNNTransform). KITTI широкий (1242×375),
    # поэтому длинная сторона (max_size) — связывающее ограничение; варьируем обе
    # границы пропорционально базовым 800/1333.
    if args.min_size is not None and hasattr(model, "transform"):
        model.transform.min_size = (args.min_size,)
    if args.max_size is not None and hasattr(model, "transform"):
        model.transform.max_size = args.max_size
    min_s = int(getattr(model.transform, "min_size", (640,))[0])
    max_s = int(getattr(model.transform, "max_size", 0))
    img_size = min_s

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9,
                          weight_decay=cfg["train"]["weight_decay"])
    # вехи снижения lr; дедуп и отсечение <1, чтобы при малом E они не схлопывались
    # в одну эпоху (иначе lr срезается несколько раз за шаг)
    milestones = sorted({m for m in (int(0.7 * args.epochs), int(0.9 * args.epochs)) if m >= 1})
    main_sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")

    print(f"== Fine-tune {args.model} из COCO-весов на KITTI (tag={tag}) ==")
    print(f"epochs={args.epochs} batch={args.batch} lr={args.lr} "
          f"min_size={min_s} max_size={max_s} params={n_params/1e6:.2f}M")

    hist = {"epoch": [], "train_loss": [], "val_epoch": [], "val_map50": [], "val_map": []}
    best_map, best_state = -1.0, None
    warmup_iters = min(1000, len(train_dl) - 1)   # линейный прогрев только в 1-й эпохе
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, nb = 0.0, 0
        for i, (imgs, targets) in enumerate(train_dl):
            # ручной линейный прогрев lr: 0.001·lr -> lr за warmup_iters итераций
            if epoch == 1 and i < warmup_iters:
                factor = 0.001 + (1 - 0.001) * i / warmup_iters
                for g in opt.param_groups:
                    g["lr"] = args.lr * factor
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda"):
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())
            nb += 1
            if i % 50 == 0:
                print(f"  эпоха {epoch:2d} [{i:4d}/{len(train_dl)}] "
                      f"loss={float(loss.detach()):.3f} lr={opt.param_groups[0]['lr']:.5f}")
        main_sched.step()
        avg = running / max(nb, 1)
        hist["epoch"].append(epoch)
        hist["train_loss"].append(avg)
        print(f"эпоха {epoch:2d}: train_loss={avg:.4f}")

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            res = evaluate(model, val_dl, device, conf, iou)
            m50 = res["metrics"]["mAP50"]
            m = res["metrics"]["mAP50-95"]
            hist["val_epoch"].append(epoch)
            hist["val_map50"].append(m50)
            hist["val_map"].append(m)
            print(f"  val: mAP@50={m50:.4f} mAP@50-95={m:.4f}")
            if m > best_map:
                best_map = m
                best_state = copy.deepcopy(model.state_dict())
                print(f"  * новый лучший (val mAP@50-95={m:.4f})")

    train_time = time.perf_counter() - t0

    # финальная оценка ЛУЧШЕЙ модели на TEST
    if best_state is not None:
        model.load_state_dict(best_state)
    print("\n== Оценка лучшей модели на test ==")
    res = evaluate(model, test_dl, device, conf, iou)

    out = {
        "model": args.model,
        "tag": tag,
        "framework": "torchvision",
        "pretrained": "COCO",
        "epochs": args.epochs,
        "img_size": img_size,
        "min_size": min_s,
        "max_size": max_s,
        "batch": args.batch,
        "params_M": round(n_params / 1e6, 2),
        "train_time_s": round(train_time, 1),
        "train_time_min": round(train_time / 60, 1),
        "metrics": res["metrics"],
        "per_class": res["per_class"],
    }
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))

    # сохранить веса лучшей модели
    logs_dir = ROOT / cfg["paths"]["logs"] / tag
    logs_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), logs_dir / "best.pt")

    print("\n== Итоговые метрики (test) ==")
    for k, v in out["metrics"].items():
        print(f"  {k:10s}: {v}")
    print(f"  время обучения: {out['train_time_min']} мин ({args.epochs} эпох)")
    print(f"  параметров: {out['params_M']} M")
    print(f"metrics -> results/metrics/{tag}.json")

    plot_curves(hist, tag)


if __name__ == "__main__":
    main()
