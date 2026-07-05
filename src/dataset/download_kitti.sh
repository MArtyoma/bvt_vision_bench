#!/usr/bin/env bash
# Скачивание KITTI 2D object detection с публичного зеркала AWS (без регистрации).
# Запускать НА ХОСТЕ (не в контейнере) — нужен только wget+unzip, GPU не требуется:
#   bash src/dataset/download_kitti.sh
# wget -c докачивает при обрыве; unzip -n не перезаписывает уже распакованное.
set -euo pipefail

DIR="data/raw/kitti"
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti"
mkdir -p "$DIR"
cd "$DIR"

echo "== Изображения (~12 ГБ) =="
wget -c "$BASE/data_object_image_2.zip"
echo "== Метки (~5 МБ) =="
wget -c "$BASE/data_object_label_2.zip"

echo "== Распаковка =="
unzip -n -q data_object_image_2.zip
unzip -n -q data_object_label_2.zip

echo "== Готово =="
echo "train images: $(ls -1 training/image_2 2>/dev/null | wc -l)"
echo "train labels: $(ls -1 training/label_2 2>/dev/null | wc -l)"
echo "Структура: $DIR/training/{image_2,label_2}, $DIR/testing/image_2"
