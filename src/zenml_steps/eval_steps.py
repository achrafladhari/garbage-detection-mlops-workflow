"""
Step ZenML pour l'évaluation et le résumé des expériences.
"""

from typing import Optional
from zenml import step


@step
def summarize_yolo_experiment(exp_name: Optional[str] = None) -> None:
    """Étape de résumé / évaluation simple pour le pipeline."""
    print()
    print("-" * 50)
    print("[summarize_yolo_experiment] Run terminé")
    if exp_name:
        print(f"   Expérience : {exp_name}")
    print("-" * 50)
    print()


@step
def export_best_model(exp_name: Optional[str] = None) -> Optional[str]:
    """Exporte le meilleur modèle."""
    from pathlib import Path
    
    if exp_name:
        run_dir = Path("runs/train") / exp_name
        best_weights = run_dir / "weights" / "best.pt"
        
        if best_weights.exists():
            print(f"[export_best_model] Modèle sauvegardé : {best_weights}")
            return str(best_weights)
    
    return None

