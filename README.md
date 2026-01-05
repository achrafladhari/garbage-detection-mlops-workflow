
# Détection d’objets (YOLO) — TP MLOps

## 1. Objectif

Ce projet vise à détecter des déchets dans des images via la détection d’objets (YOLO). Le modèle prédit des boîtes englobantes autour des déchets, avec une seule classe ("garbage").

## 2. Données


- **Dataset utilisé** : [Tiny Garbage (Roboflow)](https://universe.roboflow.com/temp-rtxbk/tiny-garbage-z2llp/dataset/2), version réduite pour des entraînements rapides et des comparaisons d’hyperparamètres.
  - Format YOLOv8, structure : `data/tiny_garbage/`
  - Config : `configs/tiny_garbage.yaml`
  - Splits : `train/`, `val/`, `test/`

Pour générer ou télécharger le dataset, utiliser le script :
```bash
python tools/make_tiny_garbage_dataset.py
```
Ce script télécharge le dataset depuis Roboflow, le convertit au format YOLO, redimensionne les images et remappe toutes les classes en une seule.

## 3. Modèle

- **Baseline** : `yolov8n.pt` (YOLOv8 nano, léger, pré-entraîné puis fine-tuné sur le dataset).
- **Avantages** : rapide, simple, idéal pour l’expérimentation MLOps.

Lancement d’un entraînement baseline :
```bash
./scripts/run_baseline.sh
```
Ce script lance l’entraînement avec les paramètres standards.

## 4. Grid Search

Pour explorer différents hyperparamètres, utiliser :
```bash
./scripts/run_grid.sh
```
Ce script lance plusieurs entraînements avec différentes valeurs de batch, epochs et taille d’image.

## 5. Entraînement personnalisé

Le script principal d’entraînement est :
```bash
python src/train_yolo.py --data configs/tiny_garbage.yaml --model yolov8n.pt --imgsz 320 --epochs 20 --batch 16 --device 0 --project runs_garbage --name v1_singleclass
```
Tous les paramètres sont configurables via la ligne de commande.

## 6. Résultats

- Les runs sont sauvegardés dans `runs_garbage/<nom_du_run>/`
- Poids : `weights/best.pt`, `weights/last.pt`
- Graphiques et métriques : `results.png`, `labels.jpg`, etc.

## 7. Métriques

- **mAP50-95** (mean Average Precision, IoU 0.50 à 0.95) : métrique principale.
- Précision (`Box(P)`), rappel (`R`), `mAP50`, `mAP50-95` affichés pendant l’entraînement.

## 8. Scripts et outils

- `tools/make_tiny_garbage_dataset.py` : téléchargement et préparation du dataset Roboflow.
- `src/train_yolo.py` : script d’entraînement YOLOv8.
- `scripts/run_baseline.sh` : lance un entraînement baseline.
- `scripts/run_grid.sh` : lance plusieurs entraînements pour grid search.

## 9. Structure du projet

```
configs/           # Configurations YOLO
data/              # Dataset images et labels
runs_garbage/      # Résultats d’entraînement
scripts/           # Scripts d’exécution
src/               # Code source principal
tools/             # Outils de préparation de données
```

