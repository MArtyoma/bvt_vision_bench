# Учебная практика БВТ — Computer Vision pipeline

Полный ML-pipeline детекции объектов: сравнение **5 моделей** (YOLO, Faster R-CNN, SSD/SSDlite, RetinaNet, DETR) на датасете **KITTI / COCO**. Предметная область — интеллектуальные транспортные системы.

## Окружение — Strix Halo (ROCm через контейнер)

Обучение идёт в контейнере на базе `rocm/pytorch`: ROCm-сборки PyTorch уже внутри, iGPU **Radeon 8060S (gfx1151)** работает нативно (проверено: `torch 2.10+rocm7.2`).

### 1. Сборка образа
```bash
podman build -t cv-practice:rocm -f Containerfile .
```

### 2. Запуск команд (обёртка `run.sh`)
Пробрасывает GPU, монтирует проект и постоянный кэш MIOpen:
```bash
chmod +x run.sh
./run.sh python -c "import torch; print(torch.cuda.get_device_name(0))"
./run.sh bash                          # интерактивная оболочка
./run.sh python bench/bench_detect.py  # бенчмарк детекторов
./run.sh python bench/bench_yolo.py    # проверка YOLO end-to-end
```

> **Всегда AMP.** На этой машине mixed precision даёт ×2.4 к скорости (fp32-путь ROCm медленный). Первый запуск любой новой модели дольше — MIOpen тюнит ядра и кэширует их в `~/.cache/miopen` (переиспользуется дальше).

## Структура проекта
```
data/{raw,processed}/     # исходные и обработанные данные (в git не коммитятся)
src/
  dataset/                # загрузка/предобработка, приведение KITTI↔COCO↔YOLO
  models/                 # обёртки моделей детекции
  training/               # цикл обучения
  evaluation/             # метрики (mAP, P/R, F1)
  utils/                  # визуализация, логирование, seed
configs/                  # YAML-конфиги экспериментов
notebooks/                # EDA
results/{plots,logs}/     # графики и логи
bench/                    # бенчмарки железа
main.py                   # точка входа: python main.py --model yolo
```

## Воспроизведение (полный сценарий)

```bash
# 0. Клон и окружение (в контейнере зависимости ставятся при сборке образа;
#    вне контейнера: pip install -r requirements.txt — torch НЕ переустанавливать!)
git clone <repository_url> && cd stud_summer_project
podman build -t cv-practice:rocm -f Containerfile .

# 1. Данные: скачать KITTI и подготовить (очистка, сплит 70/15/15 seed=42, COCO+YOLO)
bash src/dataset/download_kitti.sh              # -> data/raw/kitti
./run.sh python src/dataset/prepare_kitti.py    # -> data/processed/kitti
./run.sh python src/dataset/eda_kitti.py        # EDA-графики -> results/plots

# 2. Обучение + единая оценка (любая из 5 моделей, единая точка входа)
./run.sh python main.py --model yolov8s         # обучение + оценка
./run.sh python main.py --model faster_rcnn
./run.sh python main.py --model retinanet
./run.sh python main.py --model ssdlite
./run.sh python main.py --model detr

# 3. Эксперименты с гиперпараметрами и анализ
./run.sh python src/training/ablation_yolo.py
./run.sh python src/training/ablation_retinanet.py
./run.sh python src/evaluation/bench_speed.py            # FPS/латентность
./run.sh python src/evaluation/confusion.py              # матрицы ошибок
./run.sh python src/evaluation/visualize_predictions.py  # сравнение детекций

# 4. Сводные графики отчёта (по JSON/логам из results/, GPU не нужен)
python src/evaluation/plot_summary.py
python src/evaluation/plot_convergence.py
python src/evaluation/plot_losses.py
python src/evaluation/plot_ablation.py

# 5. EDA-ноутбук с сохранением выводов (если образ собран до добавления
#    nbconvert в requirements — первая команда доставит его в рамках запуска)
./run.sh bash -c "pip install -q nbconvert ipykernel && python -m nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb"
```

Все метрики сохраняются в `results/metrics/*.json`, графики — в `results/plots/`
(коммитятся в git: по ним собирается отчёт), логи обучения — в `results/logs/`.
Воспроизводимость: seed 42, единый сплит на диске, конфиг `configs/default.yaml`,
контейнер фиксирует стек PyTorch/ROCm.

## Железо
- **Strix Halo**: Radeon 8060S (gfx1151).
