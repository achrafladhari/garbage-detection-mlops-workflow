"""
Pipeline ZenML pour l'entraînement YOLO garbage detection.

Ce pipeline orchestre les étapes suivantes :
1. Préparation des données (DVC pull)
2. Entraînement YOLO (avec tracking MLflow)
3. Évaluation et résumé
4. Export du modèle
"""

from zenml import pipeline
from src.zenml_steps.data_steps import prepare_garbage_dataset
from src.zenml_steps.train_steps import train_yolo_garbage
from src.zenml_steps.eval_steps import summarize_yolo_experiment, export_best_model


@pipeline
def yolo_training_pipeline(
    epochs: int = 3,
    imgsz: int = 320,
    batch: int = 16,
    exp_name: str = "zenml_yolo_garbage",
):
    """Pipeline ZenML complet pour YOLO garbage detection.

    Steps :
    1) Préparer / vérifier le dataset tiny_garbage (DVC).
    2) Entraîner YOLO (logs MLflow).
    3) Afficher un résumé et pointer vers MLflow.
    4) Exporter le meilleur modèle.
    
    Args:
        epochs: Nombre d'epochs d'entraînement
        imgsz: Taille des images (carré)
        batch: Taille du batch
        exp_name: Nom de l'expérience MLflow
    """
    # Step 1: Préparer les données
    prepare_garbage_dataset()
    
    # Step 2: Entraînement YOLO
    exp = train_yolo_garbage(
        epochs=epochs, 
        imgsz=imgsz, 
        batch=batch,
        exp_name=exp_name
    )
    
    # Step 3: Résumé de l'expérience
    summarize_yolo_experiment(exp)
    
    # Step 4: Export du meilleur modèle
    export_best_model(exp)
