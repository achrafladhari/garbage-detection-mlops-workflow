#!/usr/bin/env bash
# =============================================================================
# Script de lancement du GRID SEARCH - ZenML + MLflow + Optuna
# =============================================================================
set -e

export MLFLOW_TRACKING_URI="http://localhost:5000"

echo ""
echo "======================================================================"
echo "   GRID SEARCH + OPTUNA - YOLO Garbage Detection"
echo "======================================================================"
echo ""

# Étape 1 : Grid Search avec plusieurs configurations
echo ">>> Étape 1/2 : Grid Search (variations d'hyperparamètres)"
echo "----------------------------------------------------------------------"
python -m src.zenml_pipelines.run_yolo_pipeline_grid

echo ""
echo ">>> Étape 2/2 : Optimisation Optuna (5 trials)"
echo "----------------------------------------------------------------------"
python -m src.optuna_yolo --n-trials 5 --exp-prefix optuna_garbage

echo ""
echo "======================================================================"
echo "   GRID SEARCH + OPTUNA TERMINÉS !"
echo "======================================================================"
echo "   - Résultats MLflow    : http://localhost:5000"
echo "   - Pipelines ZenML     : http://localhost:8080"
echo "   - Expériences :"
echo "       • cv_yolo_garbage (baseline + grid)"
echo "       • cv_yolo_garbage_optuna (optimisation)"
echo "======================================================================"
echo ""
