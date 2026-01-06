"""
YOLO Gateway - FastAPI API Gateway for YOLO Inference
Provides a stable /predict endpoint independent of backend implementation
"""

import os
import io
import json
import logging
from datetime import datetime
from typing import Optional

import requests
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="YOLO Garbage Detection Gateway",
    description="API Gateway for YOLO-based garbage detection inference",
    version=os.getenv("API_VERSION", "1.0.0"),
    docs_url="/docs",
    redoc_url="/redoc"
)

# Environment variables
TORCHSERVE_PREDICT_URL = os.getenv(
    "TORCHSERVE_PREDICT_URL",
    "http://localhost:8085/predictions/yolo"
)
TORCHSERVE_MANAGEMENT_URL = os.getenv(
    "TORCHSERVE_MANAGEMENT_URL",
    "http://localhost:8086/models"
)
API_VERSION = os.getenv("API_VERSION", "1.0.0")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")


class HealthResponse(BaseModel):
    status: str
    backend: str
    api_version: str
    model_version: str
    timestamp: str


class PredictionResponse(BaseModel):
    success: bool
    model_version: str
    api_version: str
    detections: list
    count: int
    inference_time_ms: Optional[float] = None


@app.get("/", tags=["Root"])
def root():
    """Root endpoint with API information"""
    return {
        "name": "YOLO Garbage Detection Gateway",
        "version": API_VERSION,
        "model_version": MODEL_VERSION,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
            "model_info": "/model/info"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """
    Health check endpoint
    Returns status of the API Gateway and backend
    """
    return HealthResponse(
        status="ok",
        backend="torchserve",
        api_version=API_VERSION,
        model_version=MODEL_VERSION,
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/health/backend", tags=["Health"])
def backend_health():
    """
    Check TorchServe backend health
    """
    try:
        resp = requests.get(
            TORCHSERVE_MANAGEMENT_URL,
            timeout=10
        )
        if resp.status_code == 200:
            return {
                "status": "ok",
                "backend": "torchserve",
                "models": resp.json()
            }
        else:
            return {
                "status": "degraded",
                "backend": "torchserve",
                "detail": resp.text
            }
    except requests.RequestException as e:
        return {
            "status": "unhealthy",
            "backend": "torchserve",
            "detail": str(e)
        }


@app.get("/model/info", tags=["Model"])
def model_info():
    """
    Get information about the deployed model
    """
    try:
        resp = requests.get(
            f"{TORCHSERVE_MANAGEMENT_URL}/yolo",
            timeout=10
        )
        if resp.status_code == 200:
            return {
                "success": True,
                "model_version": MODEL_VERSION,
                "model_info": resp.json()
            }
        else:
            raise HTTPException(
                status_code=resp.status_code,
                detail=resp.text
            )
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/predict", tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="Image file to analyze"),
    confidence: float = Query(0.05, ge=0.0, le=1.0, description="Confidence threshold")
):
    """
    Perform garbage detection on uploaded image
    
    - **file**: Image file (JPEG, PNG, etc.)
    - **confidence**: Minimum confidence threshold for detections (default: 0.25)
    
    Returns detected objects with bounding boxes and confidence scores
    """
    import time
    start_time = time.time()
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file."
        )
    
    try:
        # Read image bytes
        img_bytes = await file.read()
        
        if len(img_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        logger.info(f"Received image: {file.filename}, size: {len(img_bytes)} bytes")
        
        # Send to TorchServe
        resp = requests.post(
            TORCHSERVE_PREDICT_URL,
            data=img_bytes,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60
        )
        
        if resp.status_code != 200:
            logger.error(f"TorchServe error: {resp.status_code} - {resp.text}")
            raise HTTPException(
                status_code=502,
                detail=f"Backend inference error: {resp.text}"
            )
        
        # Parse response
        result = resp.json()
        inference_time = (time.time() - start_time) * 1000
        
        # Filter by confidence if needed
        if isinstance(result, dict) and "detections" in result:
            detections = result["detections"]
            filtered_detections = [
                d for d in detections
                if d.get("confidence", 0) >= confidence
            ]
            return {
                "success": True,
                "model_version": MODEL_VERSION,
                "api_version": API_VERSION,
                "filename": file.filename,
                "detections": filtered_detections,
                "count": len(filtered_detections),
                "inference_time_ms": round(inference_time, 2)
            }
        
        # Return raw result if format is different
        return {
            "success": True,
            "model_version": MODEL_VERSION,
            "api_version": API_VERSION,
            "filename": file.filename,
            "result": result,
            "inference_time_ms": round(inference_time, 2)
        }
        
    except requests.RequestException as e:
        logger.error(f"Request to TorchServe failed: {str(e)}")
        raise HTTPException(
            status_code=503,
            detail=f"Backend service unavailable: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.get("/version", tags=["Info"])
def version():
    """
    Get API and model version information
    """
    return {
        "api_version": API_VERSION,
        "model_version": MODEL_VERSION,
        "backend": "torchserve"
    }


@app.post("/predict/image", tags=["Inference"])
async def predict_image(
    file: UploadFile = File(..., description="Image file to analyze"),
    confidence: float = Query(0.05, ge=0.0, le=1.0, description="Confidence threshold")
):
    """
    Perform garbage detection and return annotated image with bounding boxes
    
    - **file**: Image file (JPEG, PNG, etc.)
    - **confidence**: Minimum confidence threshold for detections (default: 0.01)
    
    Returns the image with bounding boxes drawn
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file."
        )
    
    try:
        # Read image bytes
        img_bytes = await file.read()
        
        if len(img_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Open image with PIL
        original_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        
        # Send to TorchServe
        resp = requests.post(
            TORCHSERVE_PREDICT_URL,
            data=img_bytes,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60
        )
        
        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Backend inference error: {resp.text}"
            )
        
        # Parse response
        result = resp.json()
        
        # Draw bounding boxes on image
        draw = ImageDraw.Draw(original_image)
        
        if isinstance(result, dict) and "detections" in result:
            detections = result["detections"]
            for det in detections:
                if det.get("confidence", 0) >= confidence:
                    bbox = det.get("bbox", {})
                    x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
                    x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
                    conf = det.get("confidence", 0)
                    class_name = det.get("class_name", "garbage")
                    
                    # Draw rectangle
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                    
                    # Draw label
                    label = f"{class_name}: {conf:.2%}"
                    draw.rectangle([x1, y1 - 20, x1 + len(label) * 7, y1], fill="red")
                    draw.text((x1 + 2, y1 - 18), label, fill="white")
        
        # Save to bytes
        output_buffer = io.BytesIO()
        original_image.save(output_buffer, format="JPEG", quality=95)
        output_buffer.seek(0)
        
        return StreamingResponse(
            output_buffer,
            media_type="image/jpeg",
            headers={"Content-Disposition": f"attachment; filename=predicted_{file.filename}"}
        )
        
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Backend service unavailable: {str(e)}")
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Not found", "detail": str(exc.detail) if hasattr(exc, 'detail') else "Endpoint not found"}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
