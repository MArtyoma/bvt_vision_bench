"""Fine-tune DETR (HuggingFace) на KITTI из COCO-весов — 5-я модель сравнения.

DETR (facebook/detr-resnet-50) дообучается на нашем COCO-формате KITTI. Оценка —
тем же единым модулем DetectionEvaluator (TorchMetrics), что и torchvision-модели:
одинаковый mAP + разбивка по размеру объекта -> честное сравнение всех 5 моделей.
Результат — тот же JSON-формат.

Особенности DETR:
- метки классов 0..K-1 напрямую (в отличие от torchvision, где +1 под фон);
  «no-object» — внутренний класс модели, вручную не добавляем;
- DetrImageProcessor сам ресайзит/нормирует и конвертит COCO-аннотации в target;
- медленная сходимость (ориг. DETR — 500 эпох на COCO); при коротком fine-tune
  результат может недооценивать модель — это отражаем в отчёте (см. Deformable DETR).

Запуск (в контейнере):
  ./run.sh python src/training/train_detr.py --epochs 40 --batch 4
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset.kitti import KITTI_CLASSES  # noqa: E402
from src.evaluation.metrics import DetectionEvaluator  # noqa: E402
from src.utils.plotting import COLORS, save_fig, set_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"
CKPT = "facebook/detr-resnet-50"


def load_cfg():
    return yaml.safe_load(CFG.read_text())


class DetrCoco(Dataset):
    """COCO-JSON KITTI -> (pixel_values, labels) через DetrImageProcessor."""

    def __init__(self, ann_path, processor):
        import json as _json
        coco = _json.loads(Path(ann_path).read_text())
        self.processor = processor
        self.images = {im["id"]: im for im in coco["images"]}
        self.ids = sorted(self.images)
        self.anns = {i: [] for i in self.ids}
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        im = self.images[img_id]
        pil = Image.open(im["file_name"]).convert("RGB")
        # DETR ждёт COCO-формат аннотаций; category_id уже 0..7 (напрямую)
        target = {"image_id": img_id, "annotations": self.anns[img_id]}
        enc = self.processor(images=pil, annotations=target, return_tensors="pt")
        return enc["pixel_values"][0], enc["labels"][0]


class Collator:
    """Пэдит изображения разного размера в батч + строит pixel_mask (picklable)."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        # Ручной паддинг (версионно-независим: сигнатура processor.pad() менялась).
        # DETR ждёт pixel_mask: 1 — реальные пиксели, 0 — паддинг.
        pixel_values = [b[0] for b in batch]           # каждый [C, H_i, W_i]
        labels = [b[1] for b in batch]
        c = pixel_values[0].shape[0]
        max_h = max(pv.shape[1] for pv in pixel_values)
        max_w = max(pv.shape[2] for pv in pixel_values)
        n = len(pixel_values)
        padded = pixel_values[0].new_zeros((n, c, max_h, max_w))
        mask = pixel_values[0].new_zeros((n, max_h, max_w), dtype=torch.long)
        for i, pv in enumerate(pixel_values):
            h, w = pv.shape[1], pv.shape[2]
            padded[i, :, :h, :w] = pv
            mask[i, :h, :w] = 1
        return {"pixel_values": padded, "pixel_mask": mask, "labels": labels}


def cxcywh_norm_to_xyxy(boxes, H, W):
    """DETR GT (норм. cxcywh) -> xyxy в пикселях (для DetectionEvaluator)."""
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([(cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H], dim=-1)


@torch.no_grad()
def evaluate(model, processor, loader, device, conf, iou):
    model.eval()
    ev = DetectionEvaluator(conf_thres=conf, iou_thres=iou)
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        pm = batch["pixel_mask"].to(device)
        with torch.autocast("cuda"):
            outputs = model(pixel_values=pv, pixel_mask=pm)
        labels = batch["labels"]
        target_sizes = torch.stack([l["orig_size"] for l in labels]).to(device)
        # threshold=0.0 -> все 100 queries (полный PR-curve для mAP)
        results = processor.post_process_object_detection(
            outputs, threshold=0.0, target_sizes=target_sizes)
        preds, targets = [], []
        for i, l in enumerate(labels):
            H, W = l["orig_size"].tolist()
            targets.append({"boxes": cxcywh_norm_to_xyxy(l["boxes"], H, W),
                            "labels": l["class_labels"] + 1})   # 0..7 -> 1..8
            preds.append({"boxes": results[i]["boxes"],
                          "scores": results[i]["scores"],
                          "labels": results[i]["labels"] + 1})
        ev.update(preds, targets)
    return ev.compute()


def plot_curves(hist, name):
    set_style()
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(hist["epoch"], hist["train_loss"], color=COLORS["primary"], label="train loss")
    ax1.set_title("(а) Loss (train)")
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
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4, help="lr трансформера (бэкбон — ×0.1)")
    ap.add_argument("--val-interval", type=int, default=5)
    args = ap.parse_args()

    from transformers import AutoImageProcessor, DetrForObjectDetection

    torch.manual_seed(cfg["seed"])
    device = "cuda"
    ann = ROOT / cfg["data"]["coco_ann"]
    conf, iou = cfg["eval"]["conf_thres"], cfg["eval"]["iou_thres"]
    nw = cfg["train"]["workers"]
    name = "detr"

    processor = AutoImageProcessor.from_pretrained(CKPT)
    collate = Collator(processor)
    train_ds = DetrCoco(ann / "instances_train.json", processor)
    val_ds = DetrCoco(ann / "instances_val.json", processor)
    test_ds = DetrCoco(ann / "instances_test.json", processor)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=nw, collate_fn=collate, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=nw, collate_fn=collate)
    test_dl = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                         num_workers=nw, collate_fn=collate)

    # KITTI-классы: id2label 0..7. ignore_mismatched_sizes -> голова под 8 классов заново
    id2label = {i: c for i, c in enumerate(KITTI_CLASSES)}
    label2id = {c: i for i, c in id2label.items()}
    model = DetrForObjectDetection.from_pretrained(
        CKPT, num_labels=len(KITTI_CLASSES),
        id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # раздельный lr: бэкбон обучаем медленнее (стандарт DETR)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": args.lr},
         {"params": backbone, "lr": args.lr * 0.1}],
        weight_decay=1e-4)
    milestones = sorted({m for m in (int(0.8 * args.epochs),) if m >= 1})
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")

    print(f"== Fine-tune DETR ({CKPT}) из COCO-весов на KITTI ==")
    print(f"epochs={args.epochs} batch={args.batch} lr={args.lr} params={n_params/1e6:.2f}M")

    hist = {"epoch": [], "train_loss": [], "val_epoch": [], "val_map50": [], "val_map": []}
    best_map, best_state = -1.0, None
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, nb = 0.0, 0
        for i, batch in enumerate(train_dl):
            pv = batch["pixel_values"].to(device)
            pm = batch["pixel_mask"].to(device)
            labels = [{k: v.to(device) for k, v in l.items()} for l in batch["labels"]]
            with torch.autocast("cuda"):
                outputs = model(pixel_values=pv, pixel_mask=pm, labels=labels)
                loss = outputs.loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)  # стабилизация DETR
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())
            nb += 1
            if i % 100 == 0:
                print(f"  эпоха {epoch:2d} [{i:4d}/{len(train_dl)}] loss={float(loss.detach()):.3f}")
        sched.step()
        avg = running / max(nb, 1)
        hist["epoch"].append(epoch)
        hist["train_loss"].append(avg)
        print(f"эпоха {epoch:2d}: train_loss={avg:.4f}")

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            res = evaluate(model, processor, val_dl, device, conf, iou)
            m50, m = res["metrics"]["mAP50"], res["metrics"]["mAP50-95"]
            hist["val_epoch"].append(epoch)
            hist["val_map50"].append(m50)
            hist["val_map"].append(m)
            print(f"  val: mAP@50={m50:.4f} mAP@50-95={m:.4f}")
            if m > best_map:
                best_map = m
                best_state = copy.deepcopy(model.state_dict())
                print(f"  * новый лучший (val mAP@50-95={m:.4f})")

    train_time = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    print("\n== Оценка лучшей модели на test ==")
    res = evaluate(model, processor, test_dl, device, conf, iou)

    out = {
        "model": name,
        "framework": "huggingface",
        "pretrained": "COCO",
        "epochs": args.epochs,
        "img_size": 800,           # DetrImageProcessor: короткая сторона 800
        "batch": args.batch,
        "params_M": round(n_params / 1e6, 2),
        "train_time_s": round(train_time, 1),
        "train_time_min": round(train_time / 60, 1),
        "metrics": res["metrics"],
        "per_class": res["per_class"],
        "eval": "unified (TorchMetrics, единый расчёт для всех моделей)",
        "note": "DETR медленно сходится; при коротком fine-tune результат может "
                "недооценивать модель (ср. Deformable DETR).",
    }
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    logs_dir = ROOT / cfg["paths"]["logs"] / name
    logs_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), logs_dir / "best.pt")

    print("\n== Итоговые метрики (test) ==")
    for k, v in out["metrics"].items():
        print(f"  {k:12s}: {v}")
    print(f"  время обучения: {out['train_time_min']} мин ({args.epochs} эпох)")
    print(f"  параметров: {out['params_M']} M")
    print(f"metrics -> results/metrics/{name}.json")

    plot_curves(hist, name)


if __name__ == "__main__":
    main()
