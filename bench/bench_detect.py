"""Бенчмарк тренировочной пропускной способности детекторов (torchvision) на ROCm.

Меряет скорость forward+backward на СИНТЕТИЧЕСКИХ данных (качество не оценивается) —
чтобы прикинуть реальные сроки обучения детекции на Strix Halo.

Запуск:  ./run.sh python bench/bench_detect.py
"""
import time
import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    retinanet_resnet50_fpn,
    ssdlite320_mobilenet_v3_large,
)

DEV = "cuda"
NUM_CLASSES = 8


def make_batch(bs, size, n_obj=10):
    imgs, targets = [], []
    for _ in range(bs):
        imgs.append(torch.rand(3, size, size, device=DEV))
        xy1 = torch.rand(n_obj, 2, device=DEV) * (size * 0.6)
        wh = torch.rand(n_obj, 2, device=DEV) * (size * 0.3) + 8.0
        boxes = torch.cat([xy1, xy1 + wh], dim=1)
        targets.append({
            "boxes": boxes,
            "labels": torch.randint(1, NUM_CLASSES, (n_obj,), device=DEV),
        })
    return imgs, targets


def bench(name, build_fn, bs, size, iters=20, amp=True):
    try:
        model = build_fn(weights=None, num_classes=NUM_CLASSES).to(DEV).train()
        opt = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        imgs, targets = make_batch(bs, size)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = sum(model(imgs, targets).values())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        for _ in range(3):          # warmup (+ первичный тюнинг MIOpen)
            step()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        dt = time.time() - t
        print(f"{name:22s} bs={bs:<3} size={size}: "
              f"{iters * bs / dt:6.1f} img/s | {dt / iters * 1000:6.0f} ms/iter")
    except Exception as e:          # noqa: BLE001 — один сбой не должен ронять весь бенч
        print(f"{name:22s} FAILED: {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    print("-" * 70)
    bench("faster_rcnn_r50_fpn", fasterrcnn_resnet50_fpn, bs=8, size=640)
    bench("retinanet_r50_fpn", retinanet_resnet50_fpn, bs=8, size=640)
    bench("ssdlite320_mnv3", ssdlite320_mobilenet_v3_large, bs=16, size=320)
