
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

# Gestion du code (Git)

Ce projet utilise Git pour la gestion du code source. Voici quelques commandes utiles pour gérer les branches, effectuer des merges et créer des tags :

## Branches principales

- `main` : branche principale (production)
- `dev` : branche de développement

## Exemples de commandes Git

### Créer et basculer sur la branche de développement

```bash
git checkout -b dev
```

### Revenir sur la branche principale

```bash
git checkout main
```

### Fusionner la branche dev dans main (merge)

```bash
git merge --no-ff dev -m "Merge branch 'dev': implémentation du modèle — préparation release v0.1"
```

### Créer un tag pour une version

```bash
git tag -a v0.1 -m "v0.1 — modèle implémenté avant pipeline MLOps"
```

### Pousser les modifications et le tag sur le dépôt distant

```bash
git push origin main
git push origin v0.1
```

### Lister tous les tags

```bash
git tag -l
```

## Versioning des données (DVC)

Nous avons versionné le dataset avec DVC afin de stocker et reproduire les données volumineuses hors du dépôt Git.

Génération du dataset :

```bash
python tools/make_tiny_garbage_dataset.py
```
capture :

![capture 1](screenshots/1.png)

Initialisation de DVC et suivi du dataset :

```bash
dvc init
git add .dvc .gitignore
git commit -m "chore: init dvc"

dvc add data/tiny_garbage
git add data/tiny_garbage.dvc .gitignore data/.gitignore
git commit -m "dvc: track tiny_garbage dataset"
```

capture (après tracking) :

![capture 2](screenshots/2.png)

Configuration d’un remote S3 (nous avons créé un bucket S3 `mlops-dvc-abdou`) :

![capture 3](screenshots/3.png)


```bash
# exportez vos identifiants AWS dans l'environnement
export AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY
export AWS_SESSION_TOKEN=$AWS_SESSION_TOKEN
export AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION

dvc remote add -d storage2 s3://mlops-dvc-abdou
dvc push -r storage2
```
Capture (terminal après `dvc push`) :

![capture 4](screenshots/4.png)


Nous avons ensuite vérifié dans la console S3 que les fichiers étaient bien présents.

Capture (vérification S3) :

![capture 5](screenshots/5.png)

Test de reproductibilité (suppression locale + récupération depuis le remote) :

```bash
rm -rf data/tiny_garbage
dvc pull -r storage2
```

Capture (après `dvc pull`) :

![capture 6](screenshots/6.png)


Ces étapes permettent de garder l’historique des métadonnées (dans Git) tout en stockant les données réelles dans un remote (S3), facilitant le partage et la reproductibilité.

