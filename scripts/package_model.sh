#!/bin/bash
# ============================================================
# Package YOLO Model as TorchServe MAR Archive
# Uses Docker to avoid local TorchServe installation
# ============================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}  YOLO Model Packaging for TorchServe${NC}"
echo -e "${BLUE}============================================================${NC}"

# Configuration
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME="yolo"
MODEL_VERSION="${1:-1.0}"

# Paths
BEST_MODEL_SOURCE="$PROJECT_ROOT/runs/train/optuna_garbage_trial4_e5_img320_b16/weights/best.pt"
MODEL_WEIGHTS_DIR="$PROJECT_ROOT/models/weights"
TORCHSERVE_DIR="$PROJECT_ROOT/serving/torchserve"
MODEL_STORE="$TORCHSERVE_DIR/model-store"
HANDLER_FILE="$TORCHSERVE_DIR/yolo_handler.py"

echo -e "\n${YELLOW}[1/5] Checking source model...${NC}"
if [ ! -f "$BEST_MODEL_SOURCE" ]; then
    echo -e "${RED}ERROR: Best model not found at: $BEST_MODEL_SOURCE${NC}"
    echo "Please ensure you have run the Optuna optimization and the best model exists."
    exit 1
fi
echo -e "${GREEN}✓ Source model found${NC}"

echo -e "\n${YELLOW}[2/5] Copying best model to models/weights/best.pt...${NC}"
mkdir -p "$MODEL_WEIGHTS_DIR"
cp "$BEST_MODEL_SOURCE" "$MODEL_WEIGHTS_DIR/best.pt"
echo -e "${GREEN}✓ Model copied to $MODEL_WEIGHTS_DIR/best.pt${NC}"

echo -e "\n${YELLOW}[3/5] Preparing model archive directory...${NC}"
mkdir -p "$MODEL_STORE"

# Create temporary directory for packaging
TEMP_DIR=$(mktemp -d)
cp "$MODEL_WEIGHTS_DIR/best.pt" "$TEMP_DIR/best.pt"
cp "$HANDLER_FILE" "$TEMP_DIR/yolo_handler.py"

# Create extra files for dependencies
cat > "$TEMP_DIR/requirements.txt" << EOF
ultralytics>=8.0.0
pillow>=9.0.0
torch>=2.0.0
EOF

echo -e "${GREEN}✓ Model archive directory prepared${NC}"

echo -e "\n${YELLOW}[4/5] Creating MAR archive using Docker...${NC}"
echo "Model version: $MODEL_VERSION"

# Use Docker to create MAR file with timeout
timeout 120 docker run --rm \
    -v "$TEMP_DIR:/workspace" \
    -v "$MODEL_STORE:/model-store" \
    --entrypoint torch-model-archiver \
    pytorch/torchserve:latest-cpu \
        --model-name "$MODEL_NAME" \
        --version "$MODEL_VERSION" \
        --serialized-file /workspace/best.pt \
        --handler /workspace/yolo_handler.py \
        --extra-files /workspace/requirements.txt \
        --export-path /model-store \
        --force

# Cleanup temp directory
rm -rf "$TEMP_DIR"

echo -e "${GREEN}✓ MAR archive created: $MODEL_STORE/$MODEL_NAME.mar${NC}"

echo -e "\n${YELLOW}[5/5] Verifying MAR archive...${NC}"
if [ -f "$MODEL_STORE/$MODEL_NAME.mar" ]; then
    MAR_SIZE=$(du -h "$MODEL_STORE/$MODEL_NAME.mar" | cut -f1)
    echo -e "${GREEN}✓ MAR file verified: $MODEL_STORE/$MODEL_NAME.mar ($MAR_SIZE)${NC}"
else
    echo -e "${RED}ERROR: MAR file not created${NC}"
    exit 1
fi

echo -e "\n${BLUE}============================================================${NC}"
echo -e "${GREEN}  Model packaging complete!${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""
echo "MAR archive: $MODEL_STORE/$MODEL_NAME.mar"
echo "Model weights: $MODEL_WEIGHTS_DIR/best.pt"
echo ""
echo -e "${YELLOW}Next steps:${NC}"
echo "  1. Start serving: docker compose up -d"
echo "  2. Test prediction: curl -X POST 'http://localhost:8000/predict' -F 'file=@samples/cardboard.jpg'"
echo ""
