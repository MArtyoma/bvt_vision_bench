#!/usr/bin/env bash
# Обёртка для запуска команд в контейнере проекта с проброшенным iGPU (Strix Halo / ROCm).
#
# Примеры:
#   ./run.sh python -c "import torch; print(torch.cuda.get_device_name(0))"
#   ./run.sh bash                          # интерактивная оболочка
#   ./run.sh python bench/bench_detect.py
#   ./run.sh python main.py --model yolo
set -euo pipefail

IMAGE="${CV_IMAGE:-cv-practice:rocm}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIOPEN_CACHE="${HOME}/.cache/miopen"
HF_CACHE="${HOME}/.cache/huggingface"      # веса/конфиги HuggingFace (DETR)
TORCH_CACHE="${HOME}/.cache/torch"         # torch hub: COCO-веса torchvision
mkdir -p "${MIOPEN_CACHE}" "${HF_CACHE}" "${TORCH_CACHE}" \
         "${PROJECT_DIR}/.cache/ultralytics" \
         "${PROJECT_DIR}/.cache/matplotlib"

# -t только если есть терминал (чтобы работало и в пайпах, и интерактивно)
TTY_FLAGS=(-i)
[ -t 0 ] && TTY_FLAGS+=(-t)

exec podman run --rm "${TTY_FLAGS[@]}" \
    --device=/dev/kfd --device=/dev/dri \
    --group-add keep-groups \
    --security-opt seccomp=unconfined \
    --ipc=host \
    -e YOLO_CONFIG_DIR=/workspace/.cache/ultralytics \
    -e MPLCONFIGDIR=/workspace/.cache/matplotlib \
    -e HF_HOME=/root/.cache/huggingface \
    -e TORCH_HOME=/root/.cache/torch \
    -v "${MIOPEN_CACHE}:/root/.cache/miopen" \
    -v "${HF_CACHE}:/root/.cache/huggingface" \
    -v "${TORCH_CACHE}:/root/.cache/torch" \
    -v "${PROJECT_DIR}:/workspace" \
    -w /workspace \
    "${IMAGE}" "$@"
