#!/usr/bin/env bash
# =============================================================================
# Script de lancement du pipeline BASELINE - ZenML + MLflow
# =============================================================================
set -e

export MLFLOW_TRACKING_URI="http://localhost:5000"

echo ""
echo "======================================================================"
echo "   PIPELINE BASELINE - YOLO Garbage Detection (ZenML + MLflow)"
echo "======================================================================"
echo ""

python -m src.zenml_pipelines.run_yolo_pipeline_baseline

echo ""
echo "======================================================================"
echo "   PIPELINE BASELINE TERMINÉ !"
echo "======================================================================"
echo "   - Résultats MLflow    : http://localhost:5000"
echo "   - Pipelines ZenML     : http://localhost:8080"
echo "======================================================================"
echo ""
