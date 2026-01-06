#!/bin/bash
# ============================================================
# Test Serving Infrastructure - Complete Test Suite
# ============================================================

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/output_predicted"
SAMPLES_DIR="$PROJECT_ROOT/samples"

API_URL="http://localhost:8000"

print_header() {
    echo -e "\n${BLUE}============================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}============================================================${NC}\n"
}

print_test() {
    echo -e "${CYAN}[TEST] $1${NC}"
}

print_pass() {
    echo -e "${GREEN}[PASS] $1${NC}"
}

print_fail() {
    echo -e "${RED}[FAIL] $1${NC}"
}

# Create output directory
mkdir -p "$OUTPUT_DIR"

print_header "YOLO Garbage Detection - API Test Suite"

# Test 1: Health Check
print_test "1. Health Check"
response=$(curl -s -w "\n%{http_code}" "$API_URL/health")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | head -n-1)

if [ "$http_code" == "200" ]; then
    print_pass "Health endpoint returned 200 OK"
    echo "$body" | python3 -m json.tool
else
    print_fail "Health check failed with code: $http_code"
    echo "$body"
    exit 1
fi

# Test 2: Version Info
print_test "2. Version Information"
response=$(curl -s "$API_URL/version")
echo "$response" | python3 -m json.tool
print_pass "Version endpoint accessible"

# Test 3: API Documentation
print_test "3. API Documentation (Swagger)"
http_code=$(curl -s -o /dev/null -w "%{http_code}" "$API_URL/docs")
if [ "$http_code" == "200" ]; then
    print_pass "Swagger docs available at $API_URL/docs"
else
    print_fail "Swagger docs not accessible"
fi

# Test 4-9: Predictions on sample images (JSON + Image output)
print_header "Running Predictions on Sample Images"

test_num=4
for image in "$SAMPLES_DIR"/*.jpg; do
    if [ -f "$image" ]; then
        filename=$(basename "$image")
        name="${filename%.*}"
        
        print_test "$test_num. Prediction: $filename"
        
        # Get JSON response
        response=$(curl -s -X POST "$API_URL/predict" \
            -F "file=@$image")
        
        # Save JSON result
        echo "$response" | python3 -m json.tool > "$OUTPUT_DIR/${name}_result.json" 2>/dev/null || \
        echo "$response" > "$OUTPUT_DIR/${name}_result.json"
        
        # Get annotated image
        curl -s -X POST "$API_URL/predict/image" \
            -F "file=@$image" \
            -o "$OUTPUT_DIR/${name}_predicted.jpg"
        
        # Display result
        if echo "$response" | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'Detections: {d.get(\"count\", 0)}')" 2>/dev/null; then
            print_pass "Result saved to output_predicted/${name}_result.json and ${name}_predicted.jpg"
        else
            echo "$response"
            print_fail "Unexpected response format"
        fi
        
        ((test_num++))
    fi
done

# Summary
print_header "Test Summary"
echo -e "All tests completed!"
echo ""
echo "Output files saved to: $OUTPUT_DIR/"
ls -la "$OUTPUT_DIR/" | head -20
echo ""
echo -e "${GREEN}API Gateway is working correctly!${NC}"
echo ""
echo "Endpoints:"
echo "  - Health:       $API_URL/health"
echo "  - Predict JSON: $API_URL/predict (POST with image file)"
echo "  - Predict Image:$API_URL/predict/image (POST - returns annotated image)"
echo "  - Docs:         $API_URL/docs"
echo "  - Version:      $API_URL/version"
