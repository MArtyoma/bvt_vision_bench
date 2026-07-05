"""Ablation на ВТОРОЙ архитектуре — RetinaNet-R50-FPN (кросс-архитектурная проверка).

Дополняет ablation YOLOv8s (`ablation_yolo.py`): показывает, что выводы про влияние
гиперпараметров не специфичны для одной архитектуры. Закрывает ТЗ §3.6/§3.7/§8.4 на
мультиархитектурном уровне.

Две ОБУЧАЕМЫЕ оси (варьируется РОВНО одна переменная вокруг опорной точки
C0 = RetinaNet, min/max 800/1333, epochs=30, SGD lr=0.005):

  resolution : min/max 500/833, 650/1083, 800/1333   (lr=0.005 фикс.)
      KITTI широкий (1242×375) → связывающая сторона — ДЛИННАЯ (max_size); обе границы
      масштабируются пропорционально базовым 800/1333 (≈0.6). Проверяем перенос вывода
      «выше разрешение → выше mAP на мелких объектах» на другую архитектуру.
  lr         : SGD 0.02, 0.005, 0.00125              (разрешение 800/1333 фикс.)
      Гладкая кривая «качество vs learning rate» — аналог optim-оси YOLO.

Третья ось — «эпохи → качество» — берётся БЕСПЛАТНО из val-кривой базового прогона
RetinaNet (val mAP каждые 5 эпох уже в логах); здесь не считается.

Опорная точка C0 (lr=0.005 @ 800/1333) — это в точности дефолтный RetinaNet: берётся из
готового results/metrics/retinanet.json и НЕ переобучается ни в одной оси (дедуп).
Каждая новая точка обучается тем же провалидированным тренером `train.py` (subprocess) с
теми же epochs/batch. Результат агрегируется в results/metrics/ablation_retinanet.json;
уже посчитанные точки пропускаются (resumable).

Запуск (в контейнере, после основного обучения):
  ./run.sh python src/training/ablation_retinanet.py --axis all
  ./run.sh python src/training/ablation_retinanet.py --axis resolution
  ./run.sh python src/training/ablation_retinanet.py --axis lr
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
ABL_JSON = METRICS / "ablation_retinanet.json"
TRAIN = ROOT / "src" / "training" / "train.py"

MODEL = "retinanet"
EPOCHS, BATCH = 30, 8
BASE_LR = 0.005                 # опорный lr (совпадает с базовым RetinaNet)
BASE_MIN, BASE_MAX = 800, 1333  # опорное разрешение (дефолт RetinaNet)

RESOLUTIONS = [(500, 833), (650, 1083), (800, 1333)]   # lr=BASE_LR
LRS = [0.02, 0.005, 0.00125]                            # разрешение BASE_MIN/BASE_MAX


def _row(src_json, min_s, max_s, lr):
    d = json.loads(src_json.read_text())
    m = d["metrics"]
    return {
        "min_size": min_s, "max_size": max_s, "lr": lr,
        "img_size": d.get("min_size", d.get("img_size", min_s)),
        "mAP50": m.get("mAP50"), "mAP50-95": m.get("mAP50-95"),
        "mAP_small": m.get("mAP_small"), "mAP_medium": m.get("mAP_medium"),
        "mAP_large": m.get("mAP_large"),
        "precision": m.get("precision"), "recall": m.get("recall"), "f1": m.get("f1"),
        "train_time_min": d.get("train_time_min"), "params_M": d.get("params_M"),
    }


def _train(tag, min_s, max_s, lr):
    """Обучить одну точку через train.py (если ещё не обучена). Вернуть путь к JSON."""
    src = METRICS / f"{tag}.json"
    if src.exists():
        print(f"[skip] {tag}: уже обучено ({src.name})")
        return src
    print(f"\n===== RetinaNet {tag}: min/max={min_s}/{max_s}, lr={lr}, "
          f"epochs={EPOCHS} =====", flush=True)
    cmd = [sys.executable, str(TRAIN), "--model", MODEL,
           "--epochs", str(EPOCHS), "--batch", str(BATCH), "--lr", str(lr),
           "--min-size", str(min_s), "--max-size", str(max_s), "--tag", tag]
    subprocess.run(cmd, check=True)
    return src


def collect(min_s, max_s, lr):
    """Строка ablation для (разрешение, lr); опорную точку берём из базового retinanet.json."""
    if (min_s, max_s) == (BASE_MIN, BASE_MAX) and lr == BASE_LR:
        return _row(METRICS / f"{MODEL}.json", min_s, max_s, lr)      # дедуп C0
    tag = (f"{MODEL}_r{min_s}" if lr == BASE_LR
           else f"{MODEL}_lr{str(lr).replace('.', 'p')}")
    return _row(_train(tag, min_s, max_s, lr), min_s, max_s, lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["resolution", "lr", "all"], default="all")
    args = ap.parse_args()
    METRICS.mkdir(parents=True, exist_ok=True)

    out = json.loads(ABL_JSON.read_text()) if ABL_JSON.exists() else {}
    out.setdefault("model", MODEL)
    out.setdefault("epochs", EPOCHS)
    out.setdefault("batch", BATCH)

    if args.axis in ("resolution", "all"):
        rows = []
        for min_s, max_s in RESOLUTIONS:
            rows.append(collect(min_s, max_s, BASE_LR))
            out["resolution"] = {"fixed_lr": BASE_LR, "rows": rows}
            ABL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    if args.axis in ("lr", "all"):
        rows = []
        for lr in LRS:
            rows.append(collect(BASE_MIN, BASE_MAX, lr))
            out["lr"] = {"fixed_min_size": BASE_MIN, "fixed_max_size": BASE_MAX, "rows": rows}
            ABL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("\n== Ablation RetinaNet ==")
    if "resolution" in out:
        print("  [ось разрешения, lr=0.005]")
        print(f"  {'min/max':>10} {'mAP50-95':>9} {'small':>7} {'medium':>7} {'large':>7} {'мин':>6}")
        for r in out["resolution"]["rows"]:
            print(f"  {r['min_size']}/{r['max_size']:<5} {r['mAP50-95']:>9.4f} "
                  f"{r['mAP_small']:>7.4f} {r['mAP_medium']:>7.4f} {r['mAP_large']:>7.4f} "
                  f"{str(r['train_time_min']):>6}")
    if "lr" in out:
        print("  [ось learning rate, 800/1333]")
        print(f"  {'lr':>10} {'mAP50-95':>9} {'mAP50':>7} {'P':>6} {'R':>6} {'мин':>6}")
        for r in out["lr"]["rows"]:
            print(f"  {r['lr']:>10} {r['mAP50-95']:>9.4f} {r['mAP50']:>7.4f} "
                  f"{r['precision']:>6.3f} {r['recall']:>6.3f} {str(r['train_time_min']):>6}")
    print(f"\nsaved -> results/metrics/ablation_retinanet.json")


if __name__ == "__main__":
    main()
