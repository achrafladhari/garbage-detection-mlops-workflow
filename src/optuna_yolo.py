"""
Optimisation d'hyperparamètres pour YOLO garbage detection avec Optuna + MLflow.

Ce script utilise Optuna pour explorer automatiquement l'espace des hyperparamètres
et loggue chaque trial comme un run MLflow indépendant.

Usage:
    python -m src.optuna_yolo --n-trials 5 --exp-prefix optuna_garbage
"""

import argparse
import os
from pathlib import Path

import mlflow
from mlflow import log_metric, log_param
import optuna
from ultralytics import YOLO

# Désactiver l'intégration MLflow interne d'Ultralytics pour éviter les conflits
try:
    from ultralytics.utils import SETTINGS
    SETTINGS.update({"mlflow": False})
except Exception:
    pass


# Nom d'expérience MLflow / Optuna
EXPERIMENT_NAME = "cv_yolo_garbage_optuna"


def parse_args() -> argparse.Namespace:
    """Parse les arguments de la ligne de commande pour l'étude Optuna."""
    parser = argparse.ArgumentParser(
        description="Optimisation d'hyperparamètres pour YOLO garbage avec Optuna + MLflow."
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=5,
        help="Nombre d'essais (trials) dans l'étude Optuna.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/tiny_garbage.yaml",
        help="Fichier data YAML pour YOLO (dataset).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Poids YOLOv8 à utiliser comme base.",
    )
    parser.add_argument(
        "--exp-prefix",
        type=str,
        default="optuna_garbage",
        help="Préfixe pour les noms d'expériences MLflow / runs YOLO.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device pour l'entraînement (0 pour GPU, cpu pour CPU).",
    )
    return parser.parse_args()


def main() -> None:
    """Fonction principale : lance l'étude Optuna avec tracking MLflow."""
    args = parse_args()

    print()
    print("=" * 70)
    print("   OPTUNA - Optimisation d'hyperparamètres YOLO Garbage Detection")
    print("=" * 70)
    print(f"   Nombre de trials    : {args.n_trials}")
    print(f"   Dataset             : {args.data}")
    print(f"   Modèle de base      : {args.model}")
    print(f"   Device              : {args.device}")
    print("=" * 70)
    print()

    # 1) Configuration de MLflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Clés de métriques renvoyées par Ultralytics (avec parenthèses)
    MAP50_KEY = "metrics/mAP50(B)"
    MAP5095_KEY = "metrics/mAP50-95(B)"
    PREC_KEY = "metrics/precision(B)"
    RECALL_KEY = "metrics/recall(B)"

    # Stocker les résultats de chaque trial
    trial_results = []

    def objective(trial: optuna.Trial) -> float:
        """Fonction objectif Optuna."""

        # Fermer tout run MLflow actif avant d'en démarrer un nouveau
        active_run = mlflow.active_run()
        if active_run is not None:
            mlflow.end_run()

        # Hyperparamètres explorés par Optuna
        epochs = trial.suggest_int("epochs", 2, 5)
        imgsz = trial.suggest_categorical("imgsz", [256, 320, 416])
        batch = trial.suggest_categorical("batch", [8, 16, 32])
        lr0 = trial.suggest_float("lr0", 0.001, 0.01, log=True)

        exp_name = f"{args.exp_prefix}_trial{trial.number}_e{epochs}_img{imgsz}_b{batch}"

        print(f"\n--- Trial {trial.number} ---")
        print(f"    epochs={epochs}, imgsz={imgsz}, batch={batch}, lr0={lr0:.4f}")

        # Nouveau run MLflow pour ce trial
        with mlflow.start_run(run_name=exp_name):
            log_param("epochs", epochs)
            log_param("imgsz", imgsz)
            log_param("batch", batch)
            log_param("lr0", lr0)
            log_param("data_yaml", args.data)
            log_param("model", args.model)
            log_param("optuna_trial_number", trial.number)
            mlflow.set_tag("optuna_study", EXPERIMENT_NAME)

            # Entraînement YOLO
            model = YOLO(args.model)
            results = model.train(
                data=args.data,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                lr0=lr0,
                device=args.device,
                project="runs/train",
                name=exp_name,
            )

            # Récupération des métriques Ultralytics
            try:
                metrics = results.results_dict
            except Exception:
                metrics = {}

            objective_metric = 0.0

            if MAP50_KEY in metrics:
                objective_metric = float(metrics[MAP50_KEY])
                log_metric("mAP50_B", objective_metric)

            if MAP5095_KEY in metrics:
                log_metric("mAP50_95_B", float(metrics[MAP5095_KEY]))

            if PREC_KEY in metrics:
                log_metric("precision_B", float(metrics[PREC_KEY]))

            if RECALL_KEY in metrics:
                log_metric("recall_B", float(metrics[RECALL_KEY]))

            if not metrics:
                log_metric("training_finished", 1.0)

            run_dir = Path("runs/train") / exp_name
            mlflow.log_param("yolo_run_dir", str(run_dir))

            # Stocker le résultat
            trial_results.append({
                "trial": trial.number,
                "epochs": epochs,
                "imgsz": imgsz,
                "batch": batch,
                "lr0": lr0,
                "mAP50": objective_metric
            })

            print(f"    => mAP50 = {objective_metric:.4f}")

        return objective_metric

    # Création et exécution de l'étude Optuna
    study = optuna.create_study(
        direction="maximize",
        study_name=EXPERIMENT_NAME,
    )
    study.optimize(objective, n_trials=args.n_trials)

    # Affichage des résultats
    print()
    print("=" * 70)
    print("                    ÉTUDE OPTUNA TERMINÉE")
    print("=" * 70)
    print()
    print("   Résumé des trials :")
    print("   " + "-" * 64)
    print(f"   {'Trial':<8} {'epochs':<8} {'imgsz':<8} {'batch':<8} {'lr0':<10} {'mAP50':<10}")
    print("   " + "-" * 64)
    for r in trial_results:
        print(f"   {r['trial']:<8} {r['epochs']:<8} {r['imgsz']:<8} {r['batch']:<8} {r['lr0']:<10.4f} {r['mAP50']:<10.4f}")
    print("   " + "-" * 64)
    print()
    print("   ★ MEILLEURS HYPERPARAMÈTRES TROUVÉS :")
    print(f"      - Meilleure valeur mAP50 : {study.best_value:.4f}")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"      - {k} = {v:.4f}")
        else:
            print(f"      - {k} = {v}")
    print()
    print("   Consultez MLflow pour plus de détails : http://localhost:5000")
    print("   Expérience : cv_yolo_garbage_optuna")
    print()
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
