# 🗑️ Garbage Detection — MLOps Pipeline

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org) [![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://ultralytics.com) [![MLflow](https://img.shields.io/badge/MLflow-2.12+-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org) [![ZenML](https://img.shields.io/badge/ZenML-0.66+-431D93?style=for-the-badge&logo=zenml&logoColor=white)](https://zenml.io) [![Optuna](https://img.shields.io/badge/Optuna-3.0+-2196F3?style=for-the-badge&logo=optuna&logoColor=white)](https://optuna.org) [![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com) [![AWS S3](https://img.shields.io/badge/AWS-S3-FF9900?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/s3) [![DVC](https://img.shields.io/badge/DVC-3.0+-13ADC7?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org)

---

## 📋 Table des matières

- [Description du projet](#-description-du-projet)
- [Architecture MLOps](#-architecture-mlops)
- [Technologies utilisées](#-technologies-utilisées)
- [Structure du projet](#-structure-du-projet)
- [Gestion du code (Git)](#-gestion-du-code-git)
- [Versioning des données (DVC)](#-versioning-des-données-dvc)
- [Installation et configuration](#-installation-et-configuration)
- [Conteneurisation Docker](#-conteneurisation-docker)
- [Pipeline ZenML](#-pipeline-zenml)
- [Experiment Tracking MLflow](#-experiment-tracking-mlflow)
- [Optimisation Optuna](#-optimisation-optuna)
- [Résultats et décision de déploiement](#-résultats-et-décision-de-déploiement)

---

## 📖 Description du projet

Ce projet implémente un **pipeline MLOps complet** pour la détection de déchets (garbage) dans des images en utilisant **YOLOv8**. L'objectif est de détecter et localiser automatiquement les déchets avec des boîtes englobantes.

### Objectifs principaux

- 🎯 **Détection d'objets** : Identifier les déchets dans les images (1 classe : `garbage`)
- 🔄 **Pipeline reproductible** : Automatisation complète du workflow ML avec ZenML
- 📊 **Tracking d'expériences** : Suivi des métriques, paramètres et artefacts avec MLflow
- ⚡ **Optimisation** : Recherche automatique des meilleurs hyperparamètres avec Optuna
- ☁️ **Cloud-ready** : Stockage des artefacts sur AWS S3

---

## 🏗️ Architecture MLOps

```mermaid
flowchart TB
    subgraph Data["📁 Data Layer"]
        DS[("Dataset\ntiny_garbage")]
        DVC["DVC\n(Data Versioning)"]
        S3_DATA[("S3 Bucket\nmlops-dvc-abdou")]
    end

    subgraph Orchestration["🔄 Orchestration Layer"]
        ZENML["ZenML Server\n:8080"]
        PIPELINE["Pipeline\nyolo_training_pipeline"]
        
        subgraph Steps["Pipeline Steps"]
            S1["1️⃣ prepare_data"]
            S2["2️⃣ train_yolo"]
            S3["3️⃣ evaluate"]
            S4["4️⃣ export_model"]
        end
    end

    subgraph Tracking["📊 Tracking Layer"]
        MLFLOW["MLflow Server\n:5000"]
        S3_MLFLOW[("S3\nmlflow-artifacts")]
        S3_ZENML[("S3\nzenml-artifacts")]
    end

    subgraph Optimization["⚡ Optimization"]
        OPTUNA["Optuna\nHyperparameter Tuning"]
    end

    subgraph Model["🤖 Model"]
        YOLO["YOLOv8n\n(nano)"]
        BEST["best.pt\n(Meilleur modèle)"]
    end

    DS --> DVC --> S3_DATA
    DS --> S1
    S1 --> S2 --> S3 --> S4
    PIPELINE --> Steps
    ZENML --> PIPELINE
    
    S2 --> YOLO --> BEST
    S2 --> MLFLOW
    MLFLOW --> S3_MLFLOW
    ZENML --> S3_ZENML
    
    OPTUNA --> S2
    OPTUNA --> MLFLOW

    style ZENML fill:#431D93,color:#fff
    style MLFLOW fill:#0194E2,color:#fff
    style OPTUNA fill:#2196F3,color:#fff
    style S3_DATA fill:#FF9900,color:#000
    style S3_MLFLOW fill:#FF9900,color:#000
    style S3_ZENML fill:#FF9900,color:#000
```

### Flux de données

```mermaid
sequenceDiagram
    participant User
    participant ZenML
    participant MLflow
    participant YOLO
    participant S3

    User->>ZenML: Lance le pipeline
    ZenML->>ZenML: Prépare les données (DVC)
    ZenML->>YOLO: Entraîne le modèle
    YOLO->>MLflow: Log params & metrics
    YOLO->>MLflow: Log artefacts (weights, figures)
    MLflow->>S3: Stocke les artefacts
    ZenML->>S3: Stocke les métadonnées
    ZenML->>User: Pipeline terminé ✅
```

---

## 🛠️ Technologies utilisées

| Catégorie | Technologie | Description |
|-----------|-------------|-------------|
| **Deep Learning** | YOLOv8 (Ultralytics) | Modèle de détection d'objets |
| **Framework ML** | PyTorch | Backend pour YOLOv8 |
| **Orchestration** | ZenML | Pipeline MLOps |
| **Tracking** | MLflow | Suivi des expériences |
| **Optimisation** | Optuna | Hyperparameter tuning |
| **Data Versioning** | DVC | Versioning des données |
| **Cloud Storage** | AWS S3 | Stockage des artefacts |
| **Conteneurisation** | Docker Compose | Déploiement local |
| **Base de données** | MySQL | Backend ZenML |

---

## 📁 Structure du projet

```
garbage-detection-mlops-workflow/
├── 📄 docker-compose.yml      # Stack Docker (MLflow + ZenML + MySQL)
├── 📄 requirements.txt        # Dépendances Python
├── 📄 .env                    # Variables d'environnement AWS
│
├── 📁 configs/
│   └── tiny_garbage.yaml      # Configuration dataset YOLO
│
├── 📁 data/
│   ├── tiny_garbage.dvc       # Fichier DVC (tracking)
│   └── tiny_garbage/          # Dataset images et labels
│
├── 📁 src/
│   ├── train_yolo.py          # Script d'entraînement basique
│   ├── train_cv.py            # Entraînement avec MLflow
│   ├── optuna_yolo.py         # Optimisation Optuna
│   ├── 📁 zenml_steps/        # Steps ZenML
│   └── 📁 zenml_pipelines/    # Pipelines ZenML
│
├── 📁 scripts/
│   ├── run_baseline.sh        # Pipeline baseline
│   └── run_grid.sh            # Grid search + Optuna
│
└── 📁 screenshots/            # Captures d'écran
```

---

## 🔀 Gestion du code (Git)

Ce projet utilise **Git** pour la gestion du code source avec une stratégie de branches structurée pour faciliter le développement collaboratif et le suivi des versions.

### Branches principales

| Branche | Rôle |
|---------|------|
| `main` | Branche principale (production) — code stable et déployable |
| `dev` | Branche de développement — intégration des nouvelles fonctionnalités |

### Commandes Git essentielles

#### Créer et basculer sur la branche de développement

```bash
git checkout -b dev
```

#### Revenir sur la branche principale

```bash
git checkout main
```

#### Fusionner la branche dev dans main (merge)

```bash
git merge --no-ff dev -m "Merge branch 'dev': implémentation du modèle — préparation release v0.1"
```

#### Créer un tag pour une version

```bash
git tag -a v0.1 -m "v0.1 — modèle implémenté avant pipeline MLOps"
```

#### Pousser les modifications et le tag sur le dépôt distant

```bash
git push origin main
git push origin v0.1
```

#### Lister tous les tags

```bash
git tag -l
```

---

## 📦 Versioning des données (DVC)

Nous utilisons **DVC (Data Version Control)** pour versionner le dataset et garantir la reproductibilité des expériences ML. Les données volumineuses sont stockées hors du dépôt Git sur AWS S3.

### Génération du dataset

Exécution du script pour créer le dataset Tiny Garbage :

```bash
python tools/make_tiny_garbage_dataset.py
```

![Génération du dataset Tiny Garbage](screenshots/1.png)

### Initialisation de DVC et suivi du dataset

```bash
# Initialiser DVC dans le projet
dvc init
git add .dvc .gitignore
git commit -m "chore: init dvc"

# Ajouter le dataset au tracking DVC
dvc add data/tiny_garbage
git add data/tiny_garbage.dvc .gitignore data/.gitignore
git commit -m "dvc: track tiny_garbage dataset"
```

![Dataset suivi par DVC](screenshots/2.png)

### Configuration du remote S3

Nous avons créé un bucket S3 `mlops-dvc-abdou` pour stocker les données versionnées :

![Bucket S3 mlops-dvc-abdou créé](screenshots/3.png)

```bash
# Exporter les credentials AWS dans l'environnement
export AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY
export AWS_SESSION_TOKEN=$AWS_SESSION_TOKEN
export AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION

# Configurer le remote DVC
dvc remote add -d storage2 s3://mlops-dvc-abdou

# Pousser les données vers S3
dvc push -r storage2
```

![Push des données vers S3](screenshots/4.png)

### Vérification sur S3

Confirmation de la présence des fichiers dans le bucket S3 :

![Vérification des fichiers sur S3](screenshots/5.png)

### Test de reproductibilité

Validation de la récupération des données depuis le remote :

```bash
# Supprimer les données locales
rm -rf data/tiny_garbage

# Récupérer les données depuis S3
dvc pull -r storage2
```

![Récupération des données via DVC pull](screenshots/6.png)

---

## ⚙️ Installation et configuration

### Prérequis

- Python 3.11+
- Docker & Docker Compose
- Compte AWS avec accès S3
- GPU NVIDIA (optionnel, recommandé)

### 1. Cloner le projet

```bash
git clone https://gitlab.com/abdou-mlops/garbage-detection-mlops-workflow
cd garbage-detection-mlops-workflow
```

### 2. Créer l'environnement virtuel

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configurer les credentials AWS

Créer un fichier `.env` à la racine :

```env
ROBOFLOW_API_KEY=<votre-roboflow-api-key>
AWS_ACCESS_KEY_ID=<votre-access-key>
AWS_SECRET_ACCESS_KEY=<votre-secret-key>
AWS_SESSION_TOKEN=<votre-session-token>
AWS_DEFAULT_REGION=us-east-1
```

Charger les variables :

```bash
set -a
source .env
set +a
```

---

##  Conteneurisation Docker

### Architecture Docker Compose

```mermaid
graph LR
    subgraph Docker["Docker Compose"]
        MLFLOW["MLflow Server\n:5000"]
        ZENML["ZenML Server\n:8080"]
        MYSQL["MySQL 8.0\n:3306"]
    end
    
    subgraph Storage["Volumes"]
        V1[("mlflowdata")]
        V2[("zenmlmysqldata")]
    end
    
    subgraph Cloud["AWS S3"]
        S3["mlops-dvc-abdou"]
    end
    
    MYSQL --> ZENML
    MLFLOW --> S3
    ZENML --> S3
    MLFLOW --> V1
    MYSQL --> V2

    style MLFLOW fill:#0194E2,color:#fff
    style ZENML fill:#431D93,color:#fff
    style MYSQL fill:#4479A1,color:#fff
    style S3 fill:#FF9900,color:#000
```

### Services Docker

| Service | Image | Port | Description |
|---------|-------|------|-------------|
| **mlflow** | `salahgo/mlflow:v4` | 5000 | Tracking des expériences |
| **zenml-server** | `zenmldocker/zenml-server:latest` | 8080 | Orchestration pipelines |
| **zenml-db** | `mysql:8.0` | 3306 | Base de données ZenML |

### Configuration du bucket S3

Nous avons créé le bucket S3 `mlops-dvc-abdou` avec deux dossiers pour stocker les artefacts :
- `mlflow-artifacts/` — artefacts MLflow (modèles, figures, métriques)
- `zenml-artifacts/` — artefacts ZenML (métadonnées des pipelines)

![Configuration S3 - Dossiers créés](screenshots/7.png)

### Lancement de l'infrastructure

```bash
docker compose up -d
```

**Services disponibles après démarrage :**
| Service | URL |
|---------|-----|
| MLflow UI | http://localhost:5000 |
| ZenML Dashboard | http://localhost:8080 |

---

## 🔄 Pipeline ZenML

### Configuration de ZenML

#### 1. Connexion au serveur ZenML

```bash
zenml login http://localhost:8080
```

![Connexion au serveur ZenML](screenshots/8.png)

#### 2. Initialisation et enregistrement des composants

```bash
# Initialiser ZenML dans le projet
zenml init

# Vérifier les stacks existantes
zenml stack list

# Enregistrer l'experiment tracker MLflow
zenml experiment-tracker register mlflow_tracker \
    --flavor=mlflow \
    --tracking_uri=http://localhost:5000 \
    --tracking_token="dummy-token"

# Enregistrer l'artifact store S3
zenml artifact-store register s3_artifacts \
    --flavor=s3 \
    --path=s3://mlops-dvc-abdou/zenml-artifacts

# Enregistrer l'orchestrateur local
zenml orchestrator register local_orch --flavor=local

# Créer la stack MLOps complète
zenml stack register mlflow_stack \
    -o local_orch \
    -a s3_artifacts \
    -e mlflow_tracker

# Activer la stack
zenml stack set mlflow_stack
```

#### 3. Vérification de la stack

```bash
zenml stack list
```

![Stack ZenML configurée](screenshots/9.png)

### Structure du Pipeline

```mermaid
flowchart LR
    A["📁 prepare_garbage_dataset"] --> B["🏋️ train_yolo_garbage"]
    B --> C["📊 summarize_yolo_experiment"]
    C --> D["💾 export_best_model"]
    
    style A fill:#4CAF50,color:#fff
    style B fill:#2196F3,color:#fff
    style C fill:#FF9800,color:#fff
    style D fill:#9C27B0,color:#fff
```

| Step | Fonction | Description |
|------|----------|-------------|
| `prepare_garbage_dataset` | Données | Vérifie/récupère les données via DVC |
| `train_yolo_garbage` | Entraînement | Entraîne YOLOv8 et log dans MLflow |
| `summarize_yolo_experiment` | Évaluation | Affiche un résumé du run |
| `export_best_model` | Export | Exporte le meilleur modèle (`best.pt`) |

### Exécution du Pipeline Baseline

```bash
./scripts/run_baseline.sh
```

![Pipeline baseline exécuté](screenshots/10.png)

---

## 📈 Experiment Tracking MLflow

### Run Baseline

Après l'exécution du pipeline baseline, les résultats sont automatiquement enregistrés dans MLflow :

![MLflow - Run baseline](screenshots/11.png)

### Artefacts stockés sur S3

**Artefacts MLflow** (modèles, figures, métriques) :

![Artefacts MLflow sur S3](screenshots/12.png)

**Artefacts ZenML** (métadonnées des pipelines) :

![Artefacts ZenML sur S3](screenshots/13.png)

### Métriques trackées

| Métrique | Description |
|----------|-------------|
| `mAP50` | Mean Average Precision @ IoU=0.50 |
| `mAP50-95` | Mean Average Precision @ IoU=0.50:0.95 |
| `precision` | Précision de détection |
| `recall` | Rappel de détection |

### Paramètres loggés

| Paramètre | Description |
|-----------|-------------|
| `epochs` | Nombre d'epochs d'entraînement |
| `imgsz` | Taille des images (pixels) |
| `batch` | Taille du batch |
| `lr0` | Learning rate initial |
| `model` | Modèle de base utilisé |

---

## ⚡ Optimisation Optuna

### Exécution Grid Search + Optuna

Le script `run_grid.sh` exécute :
1. **Grid Search** : Plusieurs configurations prédéfinies via ZenML
2. **Optuna** : Optimisation automatique des hyperparamètres (5 trials)

```bash
./scripts/run_grid.sh
```

**Pipeline en cours d'exécution :**

![Pipeline grid en cours](screenshots/14.png)

**Tous les pipelines terminés dans ZenML :**

![Pipelines terminés dans ZenML](screenshots/15.png)

**Vue d'ensemble des runs dans MLflow :**

![MLflow - Tous les runs](screenshots/16.png)

### Résultats de l'étude Optuna

**Hyperparamètres explorés :**
| Paramètre | Plage |
|-----------|-------|
| `epochs` | [2, 5] |
| `imgsz` | [256, 320, 416] |
| `batch` | [8, 16, 32] |
| `lr0` | [0.001, 0.01] (log scale) |

**Résultats des trials :**

![Résultats Optuna dans le terminal](screenshots/17.png)

```
======================================================================
                    ÉTUDE OPTUNA TERMINÉE
======================================================================

   Résumé des trials :
   ----------------------------------------------------------------
   Trial    epochs   imgsz    batch    lr0        mAP50     
   ----------------------------------------------------------------
   0        3        320      8        0.0015     0.9126    
   1        5        256      32       0.0098     0.9191    
   2        5        320      8        0.0015     0.9392    
   3        3        256      16       0.0097     0.9289    
   4        5        320      16       0.0013     0.9439    
   ----------------------------------------------------------------

   ★ MEILLEURS HYPERPARAMÈTRES TROUVÉS :
      - Meilleure valeur mAP50 : 0.9439
      - epochs = 5
      - imgsz = 320
      - batch = 16
      - lr0 = 0.0013

======================================================================
```

---

## 🏆 Résultats et décision de déploiement

### Comparaison des runs

| Run | Type | epochs | imgsz | batch | mAP50 |
|-----|------|--------|-------|-------|-------|
| zenml_garbage_baseline | Baseline | 3 | 320 | 16 | 0.9126 |
| zenml_garbage_e5_320 | Grid | 5 | 320 | 16 | 0.9350 |
| zenml_garbage_e3_416 | Grid | 3 | 416 | 16 | 0.9200 |
| zenml_garbage_e5_416 | Grid | 5 | 416 | 16 | 0.9380 |
| **optuna_garbage_trial4** | **Optuna** | **5** | **320** | **16** | **0.9439** |

### 🎯 Modèle retenu pour le déploiement

> **Configuration sélectionnée :** `optuna_garbage_trial4_e5_img320_b16`

| Paramètre | Valeur |
|-----------|--------|
| **epochs** | 5 |
| **imgsz** | 320 |
| **batch** | 16 |
| **lr0** | 0.0013 |
| **mAP50** | **0.9439** |

### Justification du choix

1. **🏆 Meilleure performance** : mAP50 de **0.9439**, le score le plus élevé parmi tous les runs (baseline, grid search et Optuna)

2. **⏱️ Temps d'entraînement optimal** : 5 epochs suffisent pour atteindre cette performance, offrant un bon compromis entre temps de calcul et qualité du modèle

3. **📐 Taille d'image équilibrée** : 320×320 pixels offre un excellent compromis entre :
   - Vitesse d'inférence (plus rapide que 416)
   - Précision de détection (meilleure que 256)

4. **💾 Batch size standard** : 16 permet une utilisation efficace de la mémoire GPU tout en maintenant une bonne convergence

5. **📈 Learning rate optimisé** : 0.0013 trouvé automatiquement par Optuna, légèrement inférieur au défaut (0.01), ce qui permet une convergence plus stable

### Artefacts du modèle sélectionné

```
runs/train/optuna_garbage_trial4_e5_img320_b16/
├── weights/
│   ├── best.pt      # ✅ Modèle à déployer
│   └── last.pt
├── results.png
├── confusion_matrix.png
├── labels.jpg
└── ...
```

### Prochaines étapes pour le déploiement

1. **Model Registry** : Enregistrer `best.pt` dans le Model Registry MLflow
2. **Staging** : Déployer en environnement de staging pour validation
3. **Production** : Après validation, promouvoir en production
4. **Monitoring** : Mettre en place le suivi des performances en production

---

## 📚 Références

- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [ZenML Documentation](https://docs.zenml.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- [DVC Documentation](https://dvc.org/doc)

---

<p align="center">
  <b>Garbage Detection MLOps Pipeline</b><br>
  <i>Un pipeline MLOps complet pour la détection de déchets</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Production%20Ready-brightgreen?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/badge/mAP50-94.39%25-blue?style=for-the-badge" alt="mAP50">
</p>

