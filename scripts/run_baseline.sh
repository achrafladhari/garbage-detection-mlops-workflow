#!/usr/bin/env bash
set -e

python src/train_yolo.py \
  --name baseline \
  --epochs 3 \
  --imgsz 320 \
  --batch 16
