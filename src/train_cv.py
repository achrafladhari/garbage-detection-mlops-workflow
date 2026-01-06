"""
Script d'entraînement YOLO avec tracking MLflow.

Ce script entraîne un modèle YOLOv8 sur le dataset garbage et log
les paramètres, métriques et artefacts dans MLflow.
"""

import argparse
import os
from pathlib import Path

import mlflow
from mlflow import log_metric, log_param
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO with MLflow tracking.")
    parser.add_argument("--epochs", type=int, default=3, help="Nombre d'epochs")
    parser.add_argument("--imgsz", type=int, default=320, help="Taille d'image (carrée)")
    parser.add_argument("--batch", type=int, default=16, help="Taille du batch")
    parser.add_argument("--exp-name", type=str, default="cv_yolo_garbage", help="Nom d'expérience MLflow")
    parser.add_argument(
        "--data",
        type=str,
        default="configs/tiny_garbage.yaml",
        help="Fichier data YAML pour YOLO",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Poids YOLOv8 à utiliser comme base",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device pour l'entraînement (0 pour GPU, cpu pour CPU)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Configuration MLflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("cv_yolo_garbage")

    with mlflow.start_run(run_name=args.exp_name):
        # Log des hyperparamètres
        log_param("epochs", args.epochs)
        log_param("imgsz", args.imgsz)
        log_param("batch", args.batch)
        log_param("data_yaml", args.data)
        log_param("model", args.model)
        log_param("device", args.device)

        # Entraînement YOLO
        model = YOLO(args.model)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project="runs/train",
            name=args.exp_name,
        )

        # Récupération des métriques
        try:
            metrics = results.results_dict  # ultralytics >= 8.3
        except Exception:
            metrics = {}

        # Log des métriques courantes
        for key in ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"]:
            if key in metrics:
                # Nom "propre" pour MLflow (sans parenthèses)
                clean_key = key.replace("(B)", "_B").replace("metrics/", "")
                log_metric(clean_key, float(metrics[key]))

        # Log métrique fictive si rien n'est disponible
        if not metrics:
            log_metric("training_finished", 1.0)

        # Log du dossier de sortie YOLO
        run_dir = Path("runs/train") / args.exp_name
        mlflow.log_param("yolo_run_dir", str(run_dir))

        # Log des artefacts si disponibles
        if run_dir.exists():
            weights_dir = run_dir / "weights"
            if weights_dir.exists():
                for weight_file in weights_dir.glob("*.pt"):
                    mlflow.log_artifact(str(weight_file), "weights")
            
            # Log des figures de résultats
            for fig_file in run_dir.glob("*.png"):
                mlflow.log_artifact(str(fig_file), "figures")

        print(f"Entraînement terminé. Résultats YOLO dans {run_dir}")
        print("Consultez l'UI MLflow (http://localhost:5000) pour les métriques et artefacts.")


if __name__ == "__main__":
    main()
