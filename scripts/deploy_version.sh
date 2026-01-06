#!/bin/bash
# ============================================================
# Deploy Model Version - v1/v2 Deployment & Rollback Script
# Simulates versioned deployment with rollback capability
# ============================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$PROJECT_ROOT/docker-compose.yml"
MODEL_STORE="$PROJECT_ROOT/serving/torchserve/model-store"
MODELS_DIR="$PROJECT_ROOT/models/weights"
VERSIONS_DIR="$PROJECT_ROOT/models/versions"

print_header() {
    echo -e "\n${BLUE}============================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}============================================================${NC}\n"
}

print_step() {
    echo -e "${YELLOW}[$1] $2${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

show_usage() {
    echo "Usage: $0 <command> [version]"
    echo ""
    echo "Commands:"
    echo "  deploy <version>    Deploy a specific model version (v1, v2, etc.)"
    echo "  rollback <version>  Rollback to a previous version"
    echo "  list                List all available versions"
    echo "  current             Show current deployed version"
    echo "  create-v2           Create v2 from current best model (for testing)"
    echo "  simulate            Run full v1 → v2 → rollback simulation"
    echo ""
    echo "Examples:"
    echo "  $0 deploy v1"
    echo "  $0 deploy v2"
    echo "  $0 rollback v1"
    echo "  $0 simulate"
}

check_version_exists() {
    local version=$1
    if [ -f "$VERSIONS_DIR/$version/yolo.mar" ]; then
        return 0
    else
        return 1
    fi
}

list_versions() {
    print_header "Available Model Versions"
    
    if [ ! -d "$VERSIONS_DIR" ]; then
        echo "No versions directory found. Run 'deploy v1' first."
        return
    fi
    
    echo "Version    MAR File                    Size        Status"
    echo "-------    --------                    ----        ------"
    
    for version_dir in "$VERSIONS_DIR"/*/; do
        if [ -d "$version_dir" ]; then
            version=$(basename "$version_dir")
            mar_file="$version_dir/yolo.mar"
            if [ -f "$mar_file" ]; then
                size=$(du -h "$mar_file" | cut -f1)
                current_mar="$MODEL_STORE/yolo.mar"
                if [ -f "$current_mar" ] && cmp -s "$mar_file" "$current_mar"; then
                    status="${GREEN}[ACTIVE]${NC}"
                else
                    status=""
                fi
                printf "%-10s %-27s %-11s %b\n" "$version" "yolo.mar" "$size" "$status"
            fi
        fi
    done
}

current_version() {
    print_header "Current Deployed Version"
    
    if [ ! -f "$MODEL_STORE/yolo.mar" ]; then
        echo "No model currently deployed."
        return
    fi
    
    # Try to identify the version
    for version_dir in "$VERSIONS_DIR"/*/; do
        if [ -d "$version_dir" ]; then
            version=$(basename "$version_dir")
            mar_file="$version_dir/yolo.mar"
            if [ -f "$mar_file" ] && cmp -s "$mar_file" "$MODEL_STORE/yolo.mar"; then
                echo -e "Current version: ${GREEN}$version${NC}"
                return
            fi
        fi
    done
    
    echo "Current version: Unknown (custom deployment)"
}

deploy_version() {
    local version=$1
    print_header "Deploying Model Version: $version"
    
    # Create version directory if it doesn't exist (for v1 initial deploy)
    mkdir -p "$VERSIONS_DIR/$version"
    
    if [ "$version" == "v1" ] && [ ! -f "$VERSIONS_DIR/v1/yolo.mar" ]; then
        print_step "1/4" "Creating v1 from current model..."
        
        # Package the model first if MAR doesn't exist
        if [ ! -f "$MODEL_STORE/yolo.mar" ]; then
            bash "$PROJECT_ROOT/scripts/package_model.sh" "1.0"
        fi
        
        # Save as v1
        cp "$MODEL_STORE/yolo.mar" "$VERSIONS_DIR/v1/yolo.mar"
        
        # Create version metadata
        cat > "$VERSIONS_DIR/v1/metadata.json" << EOF
{
    "version": "v1",
    "model_source": "optuna_garbage_trial4_e5_img320_b16",
    "mAP50": 0.9439,
    "created_at": "$(date -Iseconds)",
    "description": "Initial production model - Optuna optimized"
}
EOF
        print_success "v1 created from best Optuna model"
    fi
    
    if ! check_version_exists "$version"; then
        print_error "Version $version does not exist!"
        echo "Available versions:"
        list_versions
        exit 1
    fi
    
    print_step "2/4" "Stopping current services..."
    docker compose -f "$COMPOSE_FILE" down 2>/dev/null || true
    print_success "Services stopped"
    
    print_step "3/4" "Deploying $version..."
    cp "$VERSIONS_DIR/$version/yolo.mar" "$MODEL_STORE/yolo.mar"
    
    # Update API Gateway environment
    sed -i "s/MODEL_VERSION=.*/MODEL_VERSION=$version/" "$COMPOSE_FILE" 2>/dev/null || \
    sed -i '' "s/MODEL_VERSION=.*/MODEL_VERSION=$version/" "$COMPOSE_FILE"
    
    print_success "Model $version copied to model-store"
    
    print_step "4/4" "Starting services with $version..."
    docker compose -f "$COMPOSE_FILE" up -d
    
    echo ""
    print_success "Deployment complete!"
    echo ""
    echo -e "Model version ${GREEN}$version${NC} is now deployed."
    echo ""
    echo "Endpoints:"
    echo "  - API Gateway: http://localhost:8000"
    echo "  - Health:      http://localhost:8000/health"
    echo "  - Predict:     http://localhost:8000/predict"
    echo "  - Docs:        http://localhost:8000/docs"
}

rollback_version() {
    local version=$1
    print_header "Rolling Back to Version: $version"
    
    if ! check_version_exists "$version"; then
        print_error "Version $version does not exist!"
        list_versions
        exit 1
    fi
    
    # Same as deploy
    deploy_version "$version"
    
    echo ""
    echo -e "${CYAN}Rollback to $version completed successfully!${NC}"
}

create_v2() {
    print_header "Creating v2 Model Version"
    
    mkdir -p "$VERSIONS_DIR/v2"
    
    # For simulation, we'll use the same model but with different metadata
    # In real scenario, this would be a new trained model
    
    print_step "1/3" "Packaging model as v2..."
    
    # Create MAR with version 2.0
    bash "$PROJECT_ROOT/scripts/package_model.sh" "2.0"
    
    # Copy to versions
    cp "$MODEL_STORE/yolo.mar" "$VERSIONS_DIR/v2/yolo.mar"
    
    print_step "2/3" "Creating v2 metadata..."
    cat > "$VERSIONS_DIR/v2/metadata.json" << EOF
{
    "version": "v2",
    "model_source": "optuna_garbage_trial4_e5_img320_b16",
    "mAP50": 0.9439,
    "created_at": "$(date -Iseconds)",
    "description": "Updated model v2 - Same weights for demo, in production would be retrained"
}
EOF
    
    print_step "3/3" "Restoring v1 in model-store..."
    cp "$VERSIONS_DIR/v1/yolo.mar" "$MODEL_STORE/yolo.mar"
    
    print_success "v2 created successfully!"
    echo ""
    echo "You can now deploy v2 with: $0 deploy v2"
}

simulate_deployment() {
    print_header "v1 → v2 → Rollback Simulation"
    
    echo -e "${CYAN}This simulation will demonstrate:${NC}"
    echo "  1. Deploy v1 (baseline)"
    echo "  2. Test v1 predictions"
    echo "  3. Deploy v2 (upgrade)"
    echo "  4. Test v2 predictions"
    echo "  5. Rollback to v1"
    echo "  6. Verify rollback"
    echo ""
    
    read -p "Continue with simulation? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Simulation cancelled."
        exit 0
    fi
    
    # Step 1: Deploy v1
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 1: Deploy v1${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    deploy_version "v1"
    
    echo ""
    echo "Waiting for services to be ready (30s)..."
    sleep 30
    
    # Step 2: Test v1
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 2: Test v1 Predictions${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "Testing health endpoint..."
    curl -s http://localhost:8000/health | python3 -m json.tool
    echo ""
    echo "Testing prediction with cardboard.jpg..."
    curl -s -X POST "http://localhost:8000/predict" \
        -F "file=@$PROJECT_ROOT/samples/cardboard.jpg" | python3 -m json.tool
    
    # Step 3: Create and deploy v2
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 3: Create and Deploy v2${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    create_v2
    deploy_version "v2"
    
    echo ""
    echo "Waiting for services to be ready (30s)..."
    sleep 30
    
    # Step 4: Test v2
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 4: Test v2 Predictions${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "Testing health endpoint (should show v2)..."
    curl -s http://localhost:8000/health | python3 -m json.tool
    echo ""
    echo "Testing prediction with plastic.jpg..."
    curl -s -X POST "http://localhost:8000/predict" \
        -F "file=@$PROJECT_ROOT/samples/plastic.jpg" | python3 -m json.tool
    
    # Step 5: Rollback to v1
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 5: Rollback to v1${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    rollback_version "v1"
    
    echo ""
    echo "Waiting for services to be ready (30s)..."
    sleep 30
    
    # Step 6: Verify rollback
    echo ""
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  STEP 6: Verify Rollback${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "Testing health endpoint (should show v1)..."
    curl -s http://localhost:8000/health | python3 -m json.tool
    echo ""
    echo "Testing prediction with trash.jpg..."
    curl -s -X POST "http://localhost:8000/predict" \
        -F "file=@$PROJECT_ROOT/samples/trash.jpg" | python3 -m json.tool
    
    # Summary
    echo ""
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${GREEN}  SIMULATION COMPLETE!${NC}"
    echo -e "${BLUE}============================================================${NC}"
    echo ""
    echo "Summary:"
    echo "  ✓ v1 deployed and tested"
    echo "  ✓ v2 created and deployed"
    echo "  ✓ v2 tested"
    echo "  ✓ Rollback to v1 performed"
    echo "  ✓ v1 re-verified after rollback"
    echo ""
    echo "Current status:"
    current_version
    echo ""
    list_versions
}

# Main script
case "${1:-}" in
    deploy)
        if [ -z "${2:-}" ]; then
            echo "Error: Version required. Usage: $0 deploy <version>"
            exit 1
        fi
        deploy_version "$2"
        ;;
    rollback)
        if [ -z "${2:-}" ]; then
            echo "Error: Version required. Usage: $0 rollback <version>"
            exit 1
        fi
        rollback_version "$2"
        ;;
    list)
        list_versions
        ;;
    current)
        current_version
        ;;
    create-v2)
        create_v2
        ;;
    simulate)
        simulate_deployment
        ;;
    *)
        show_usage
        exit 1
        ;;
esac
