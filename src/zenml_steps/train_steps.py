"""
Step ZenML pour l'entraînement YOLO avec tracking MLflow.
"""

import subprocess
import os
from typing import Optional
from zenml import step


@step
def train_yolo_garbage(
    epochs: int = 3,
    imgsz: int = 320,
    batch: int = 16,
    exp_name: str = "zenml_yolo_garbage",
) -> Optional[str]:
    """Lance l'entraînement YOLO garbage en appelant src/train_cv.py.

    Les métriques et artefacts sont loggés dans MLflow.
    Ce step renvoie le nom de l'expérience MLflow utilisée.
    """
    # S'assurer que MLFLOW_TRACKING_URI est configuré
    if "MLFLOW_TRACKING_URI" not in os.environ:
        os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
    
    cmd = [
        "python",
        "-m",
        "src.train_cv",
        "--epochs",
        str(epochs),
        "--imgsz",
        str(imgsz),
        "--batch",
        str(batch),
        "--exp-name",
        exp_name,
    ]

    print(f"[train_yolo_garbage] Commande : {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print("[train_yolo_garbage] Entraînement YOLO terminé avec une ERREUR.")
    else:
        print("[train_yolo_garbage] Entraînement YOLO terminé avec SUCCÈS.")

    return exp_name
