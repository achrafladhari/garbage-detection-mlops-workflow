#!/usr/bin/env bash
set -e

# Grid search (runs courts)
python src/train_yolo.py --name grid_e5        --epochs 5 --imgsz 320 --batch 16
python src/train_yolo.py --name grid_img256    --epochs 3 --imgsz 256 --batch 16
python src/train_yolo.py --name grid_batch8    --epochs 3 --imgsz 320 --batch 8
python src/train_yolo.py --name grid_batch32   --epochs 3 --imgsz 320 --batch 32
python src/train_yolo.py --name grid_e5_img256 --epochs 5 --imgsz 256 --batch 16
