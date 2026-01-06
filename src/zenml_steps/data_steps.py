"""
Step ZenML pour la préparation des données.
"""

import subprocess
from zenml import step


@step
def prepare_garbage_dataset() -> None:
    """Prépare / vérifie le dataset tiny_garbage via DVC.

    - si un remote DVC est configuré : dvc pull pour récupérer les données
    - sinon : le script ne fait qu'afficher un message.
    """
    print("[prepare_garbage_dataset] Vérification du dataset tiny_garbage avec DVC...")
    try:
        result = subprocess.run(["dvc", "pull", "-r", "storage2"], check=False, capture_output=True, text=True)
        if result.returncode == 0:
            print("[prepare_garbage_dataset] Données récupérées depuis DVC avec succès.")
        else:
            print(f"[prepare_garbage_dataset] DVC pull terminé avec code: {result.returncode}")
            if result.stderr:
                print(f"  Stderr: {result.stderr}")
    except FileNotFoundError:
        print("[prepare_garbage_dataset] DVC non trouvé dans l'environnement. Vérifions que les données sont présentes localement.")
    
    # Vérification de la présence des données
    from pathlib import Path
    data_path = Path("data/tiny_garbage")
    if data_path.exists():
        train_images = list((data_path / "images/train").glob("*"))
        val_images = list((data_path / "images/val").glob("*"))
        test_images = list((data_path / "images/test").glob("*"))
        print(f"[prepare_garbage_dataset] Dataset trouvé:")
        print(f"  - Train: {len(train_images)} images")
        print(f"  - Val: {len(val_images)} images")
        print(f"  - Test: {len(test_images)} images")
    else:
        print("[prepare_garbage_dataset] ATTENTION: Le dataset n'est pas présent dans data/tiny_garbage")
