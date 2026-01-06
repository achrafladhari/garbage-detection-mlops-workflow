"""
Script de lancement du pipeline ZenML en mode "baseline".
"""

from __future__ import annotations

from .yolo_training_pipeline import yolo_training_pipeline


def main() -> None:
    """Lance un run baseline du pipeline YOLO garbage via ZenML."""
    print()
    print(">>> Lancement du pipeline BASELINE")
    
    yolo_training_pipeline(
        epochs=3,
        imgsz=320,
        batch=16,
        exp_name="zenml_garbage_baseline",
    )
    
    print(">>> Pipeline BASELINE terminé")
    print()


if __name__ == "__main__":
    main()
