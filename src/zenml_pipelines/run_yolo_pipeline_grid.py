"""
Script de lancement d'une "grille" de runs du pipeline ZenML.
"""

from __future__ import annotations

from .yolo_training_pipeline import yolo_training_pipeline


def main() -> None:
    """Lance plusieurs runs du pipeline YOLO garbage avec différents paramètres."""
    
    configs = [
        {"epochs": 3, "imgsz": 320, "batch": 16, "exp_name": "zenml_garbage_e3_320"},
        {"epochs": 5, "imgsz": 320, "batch": 16, "exp_name": "zenml_garbage_e5_320"},
        {"epochs": 3, "imgsz": 416, "batch": 16, "exp_name": "zenml_garbage_e3_416"},
        {"epochs": 5, "imgsz": 416, "batch": 16, "exp_name": "zenml_garbage_e5_416"},
    ]

    total = len(configs)
    for i, cfg in enumerate(configs, 1):
        print(f"\n>>> [{i}/{total}] Configuration : {cfg['exp_name']}")
        yolo_training_pipeline(**cfg)
        print(f">>> [{i}/{total}] Terminé")

    print("\n>>> Grid Search terminé")


if __name__ == "__main__":
    main()
