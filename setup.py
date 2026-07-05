"""Установка пакета проекта (учебная практика БВТ — CV pipeline детекции).

ВАЖНО: torch / torchvision СОЗНАТЕЛЬНО не указаны в install_requires. В проекте они
берутся из ROCm-образа (`docker.io/rocm/pytorch:latest`, см. Containerfile/README);
установка их с PyPI заменит ROCm-сборку на CPU/CUDA и сломает работу на iGPU
(gfx1151). Прикладные зависимости — в requirements.txt (тоже без torch).

Установка в режиме разработки (внутри контейнера):
    pip install -e .
"""
from setuptools import find_packages, setup

setup(
    name="cv-practice-detection",
    version="0.1.0",
    description="Сравнение современных детекторов объектов на KITTI (учебная практика БВТ)",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
    # Только «лёгкие» зависимости; torch/torchvision — из ROCm-образа (см. докстринг).
    install_requires=[
        "ultralytics>=8.4",
        "transformers>=4.40",
        "torchmetrics>=1.3",
        "pycocotools>=2.0",
        "pyyaml>=6.0",
        "pandas>=2.0",
        "matplotlib>=3.7",
        "numpy>=1.24",
    ],
)
