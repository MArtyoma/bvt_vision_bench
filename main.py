"""Точка входа проекта (единый CLI-диспетчер).

Запускает обучение/оценку выбранной модели, маршрутизируя в нужный модуль
src/training и src/evaluation по фреймворку модели. Реализует сценарий из ТЗ §11.4:

  ./run.sh python main.py --model yolov8s            # обучение + оценка
  ./run.sh python main.py --model faster_rcnn --mode train
  ./run.sh python main.py --model detr --mode train
  ./run.sh python main.py --model retinanet --mode eval

Модели и их фреймворки:
  ultralytics : yolov8s, yolov8n, yolov8m, yolo11s, ...  (src/training/train_yolo.py)
  torchvision : faster_rcnn, retinanet, ssdlite          (src/training/train.py)
  huggingface : detr                                      (src/training/train_detr.py)

Фактическая логика вынесена в отдельные модули (модульная архитектура по ТЗ §11);
здесь — единая маршрутизация и проброс общих флагов.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TORCHVISION = {"faster_rcnn", "retinanet", "ssdlite"}


def framework(model: str) -> str:
    if model in TORCHVISION:
        return "torchvision"
    if model == "detr":
        return "huggingface"
    if model.startswith(("yolov", "yolo")):
        return "ultralytics"
    raise SystemExit(f"Неизвестная модель: {model!r} "
                     "(yolov8s | faster_rcnn | retinanet | ssdlite | detr)")


def run(cmd):
    print(f"[main] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def train_cmd(model, fw, args):
    py = sys.executable
    if fw == "ultralytics":
        c = [py, "src/training/train_yolo.py", "--model", model, "--force-amp"]
        if args.epochs is not None:
            c += ["--epochs", str(args.epochs)]
        return c
    if fw == "torchvision":
        c = [py, "src/training/train.py", "--model", model]
        if args.epochs is not None:
            c += ["--epochs", str(args.epochs)]
        return c
    # huggingface / DETR
    c = [py, "src/training/train_detr.py"]
    if args.epochs is not None:
        c += ["--epochs", str(args.epochs)]
    return c


def main():
    ap = argparse.ArgumentParser(description="CV practice pipeline — единый диспетчер")
    ap.add_argument("--model", required=True,
                    help="yolov8s | faster_rcnn | retinanet | ssdlite | detr | ...")
    ap.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=None,
                    help="переопределить число эпох (иначе — дефолт модуля)")
    args = ap.parse_args()

    fw = framework(args.model)
    print(f"[main] model={args.model} framework={fw} mode={args.mode}")

    if args.mode in ("train", "all"):
        rc = run(train_cmd(args.model, fw, args))
        if rc != 0:
            raise SystemExit(f"[main] обучение завершилось с кодом {rc}")

    if args.mode in ("eval", "all"):
        # DETR оценивается внутри своего train-скрипта (единый расчёт там же);
        # для YOLO и torchvision — единая пере-оценка через eval_model.py.
        if fw == "huggingface":
            print("[main] DETR: единая оценка выполняется внутри train_detr.py — "
                  "отдельный eval не требуется.")
        else:
            rc = run([sys.executable, "src/evaluation/eval_model.py", "--model", args.model])
            if rc != 0:
                raise SystemExit(f"[main] оценка завершилась с кодом {rc}")


if __name__ == "__main__":
    main()
