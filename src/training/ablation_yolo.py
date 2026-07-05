"""Ablation-эксперименты на YOLOv8s: «зависимость качества от гиперпараметров».

Закрывает требование ТЗ §3.6/§3.7/§8.4 (эксперименты с разными гиперпараметрами +
график «зависимость качества от параметров») и критерий §5 «глубина экспериментов».

Идея — общая ОПОРНАЯ точка C0 и варьирование РОВНО ОДНОЙ переменной вокруг неё:
    C0 = YOLOv8s, imgsz=640, epochs=30, optimizer=SGD, lr0=0.01
Оси (каждая — свой график qual vs param):
    imgsz : 416 / 512 / 640 / 768         (модель s, 30 эпох, SGD)
    model : yolov8n / yolov8s / yolov8m    (imgsz 640, 30 эпох, SGD)
    optim : SGD·0.01 / AdamW·1e-3 / AdamW·1e-4  (модель s, imgsz 640, 30 эпох)
    epochs: 10/20/30/50 — БЕЗ обучения, из results.csv готового baseline (val-кривая)

Все прогоны на одном test-сплите единым test-val ultralytics → сопоставимо с baseline.
Точка C0 обучается ОДИН раз (дедуп по сигнатуре), даже если запросить все оси.
Результаты дописываются в results/metrics/ablation.json (устойчиво к прерыванию).

Запуск (в контейнере, по одной оси или все сразу):
  ./run.sh python src/training/ablation_yolo.py --axis imgsz
  ./run.sh python src/training/ablation_yolo.py --axis model
  ./run.sh python src/training/ablation_yolo.py --axis optim
  ./run.sh python src/training/ablation_yolo.py --axis epochs
  ./run.sh python src/training/ablation_yolo.py --axis all
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "default.yaml"
ABL_JSON = ROOT / "results" / "metrics" / "ablation.json"

# опорная конфигурация (одна переменная меняется за раз)
C0 = {"model": "yolov8s", "imgsz": 640, "epochs": 30, "optimizer": "SGD", "lr0": 0.01}


def load_cfg():
    return yaml.safe_load(CFG.read_text())


def _sig(cfg):
    """Сигнатура конфигурации для дедупликации уже посчитанных точек."""
    return f"{cfg['model']}_{cfg['imgsz']}_{cfg['optimizer']}_{cfg['lr0']:g}_{cfg['epochs']}ep"


def _load_records():
    if ABL_JSON.exists():
        return json.loads(ABL_JSON.read_text())
    return []


def _save_records(recs):
    ABL_JSON.parent.mkdir(parents=True, exist_ok=True)
    ABL_JSON.write_text(json.dumps(recs, ensure_ascii=False, indent=2))


def train_one(cfg_run, axis, cfg):
    """Обучить одну YOLO-конфигурацию, вернуть запись метрик (test)."""
    from ultralytics import YOLO

    data_yaml = str(ROOT / cfg["data"]["yolo_yaml"])
    logs_dir = ROOT / cfg["paths"]["logs"]
    tag = "abl_" + _sig(cfg_run)
    print(f"\n== [{axis}] {tag} ==")

    model = YOLO(f"{cfg_run['model']}.pt")
    n_params = sum(p.numel() for p in model.model.parameters())
    t0 = time.perf_counter()
    model.train(
        data=data_yaml, epochs=cfg_run["epochs"], imgsz=cfg_run["imgsz"],
        batch=cfg["train"]["batch"], optimizer=cfg_run["optimizer"], lr0=cfg_run["lr0"],
        weight_decay=cfg["train"]["weight_decay"], momentum=cfg["train"]["momentum"],
        amp=True, workers=cfg["train"]["workers"], device=cfg["train"]["device"],
        seed=cfg["seed"], project=str(logs_dir), name=tag, exist_ok=True, verbose=False,
    )
    train_time = time.perf_counter() - t0

    m = model.val(data=data_yaml, split="test", imgsz=cfg_run["imgsz"],
                  batch=cfg["train"]["batch"], device=cfg["train"]["device"],
                  project=str(logs_dir), name=f"{tag}_test", exist_ok=True).box
    p, r = float(m.mp), float(m.mr)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {
        "axis": axis, "tag": tag, "sig": _sig(cfg_run), "split": "test",
        **cfg_run, "params_M": round(n_params / 1e6, 2),
        "train_time_min": round(train_time / 60, 1),
        "mAP50": round(float(m.map50), 4), "mAP50-95": round(float(m.map), 4),
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
    }


def run_axis_train(axis, configs, cfg):
    """Обучить список конфигураций, пропуская уже посчитанные (по сигнатуре)."""
    recs = _load_records()
    done = {r["sig"] for r in recs if r.get("split") == "test"}
    for cr in configs:
        s = _sig(cr)
        if s in done:
            print(f"[skip] {s} — уже посчитано, переиспользуем")
            # переиспользованную точку помечаем и текущей осью (для графика)
            for r in recs:
                if r["sig"] == s and axis not in r.get("axes", [r.get("axis")]):
                    r.setdefault("axes", [r.get("axis")])
                    if axis not in r["axes"]:
                        r["axes"].append(axis)
            continue
        rec = train_one(cr, axis, cfg)
        rec["axes"] = [axis]
        recs.append(rec)
        done.add(s)
        _save_records(recs)          # сохраняем после КАЖДОГО прогона
        print(f"  mAP@50-95={rec['mAP50-95']} mAP@50={rec['mAP50']} "
              f"params={rec['params_M']}M time={rec['train_time_min']}мин")
    _save_records(recs)


def run_axis_epochs(cfg):
    """Ось 'epochs' — БЕЗ обучения: val mAP по эпохам из results.csv baseline."""
    import pandas as pd
    csv = ROOT / cfg["paths"]["logs"] / "yolov8s" / "results.csv"
    if not csv.exists():
        print(f"[epochs] нет {csv} — сначала должен быть baseline yolov8s. Пропуск.")
        return
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    recs = _load_records()
    recs = [r for r in recs if r.get("axis") != "epochs"]   # перезаписываем ось целиком
    for ep in (10, 20, 30, 50):
        row = df[df["epoch"] == ep]
        if row.empty:
            continue
        recs.append({
            "axis": "epochs", "axes": ["epochs"], "split": "val",
            "tag": f"epochs_{ep}", "model": "yolov8s", "imgsz": 640,
            "optimizer": "SGD", "lr0": 0.01, "epochs": int(ep),
            "mAP50": round(float(row["metrics/mAP50(B)"].iloc[0]), 4),
            "mAP50-95": round(float(row["metrics/mAP50-95(B)"].iloc[0]), 4),
        })
    _save_records(recs)
    print(f"[epochs] извлечено из results.csv (val) для 10/20/30/50 эпох")


def build_configs(axis):
    """Список конфигураций для оси (варьируем одну переменную вокруг C0)."""
    if axis == "imgsz":
        return [{**C0, "imgsz": s} for s in (416, 512, 640, 768)]
    if axis == "model":
        return [{**C0, "model": m} for m in ("yolov8n", "yolov8s", "yolov8m")]
    if axis == "optim":
        return [{**C0, "optimizer": "SGD", "lr0": 0.01},
                {**C0, "optimizer": "AdamW", "lr0": 1e-3},
                {**C0, "optimizer": "AdamW", "lr0": 1e-4}]
    return []


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True,
                    choices=["imgsz", "model", "optim", "epochs", "all"])
    args = ap.parse_args()

    # AMP-самопроверка ultralytics ложно падает на ROCm — глушим (корректность AMP
    # подтверждена бенчмарком, см. WORKLOG Этап 4/7). Все ablation-прогоны с AMP.
    import ultralytics.engine.trainer as _trainer
    _trainer.check_amp = lambda *a, **k: True
    print("[force-amp] самопроверка AMP отключена, AMP включён")

    axes = ["imgsz", "model", "optim", "epochs"] if args.axis == "all" else [args.axis]
    for axis in axes:
        if axis == "epochs":
            run_axis_epochs(cfg)
        else:
            run_axis_train(axis, build_configs(axis), cfg)

    print(f"\nsaved -> results/metrics/ablation.json ({len(_load_records())} записей)")


if __name__ == "__main__":
    main()
