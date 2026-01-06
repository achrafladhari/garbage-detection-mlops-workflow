"""
TorchServe Custom Handler for YOLO Garbage Detection Model
"""

import io
import json
import base64
import logging
from PIL import Image
import torch
from ts.torch_handler.base_handler import BaseHandler
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class YOLOHandler(BaseHandler):
    """
    Custom handler for YOLO model inference on TorchServe
    """

    def __init__(self):
        super().__init__()
        self.model = None
        self.device = None
        self.initialized = False
        self.class_names = ["garbage"]

    def initialize(self, context):
        """
        Initialize the model and load weights
        """
        self.manifest = context.manifest
        properties = context.system_properties
        model_dir = properties.get("model_dir")
        
        # Set device
        self.device = torch.device(
            "cuda:" + str(properties.get("gpu_id"))
            if torch.cuda.is_available() and properties.get("gpu_id") is not None
            else "cpu"
        )
        
        # Load YOLO model
        model_path = f"{model_dir}/best.pt"
        logger.info(f"Loading YOLO model from {model_path}")
        
        self.model = YOLO(model_path)
        self.model.to(self.device)
        
        self.initialized = True
        logger.info(f"YOLO model loaded successfully on {self.device}")

    def preprocess(self, data):
        """
        Preprocess the input images
        """
        images = []
        
        for row in data:
            # Get image data from request
            image_data = row.get("data") or row.get("body")
            
            if isinstance(image_data, str):
                # Base64 encoded image
                image_data = base64.b64decode(image_data)
            
            if isinstance(image_data, (bytes, bytearray)):
                # Convert bytes to PIL Image
                image = Image.open(io.BytesIO(image_data))
                images.append(image)
            else:
                logger.warning(f"Unsupported input type: {type(image_data)}")
        
        return images

    def inference(self, images):
        """
        Run inference on preprocessed images
        """
        if not images:
            return []
        
        results = []
        for image in images:
            # Run YOLO inference with proper parameters
            result = self.model.predict(
                source=image,
                imgsz=320,
                conf=0.05,  # Optimal threshold for single detection
                iou=0.5,    # NMS IoU threshold to remove overlapping boxes
                max_det=10, # Maximum detections per image
                verbose=False
            )
            results.append(result[0])
        
        return results

    def postprocess(self, inference_results):
        """
        Format inference results for response
        """
        outputs = []
        
        for result in inference_results:
            detections = []
            
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    box = boxes[i]
                    detection = {
                        "class_id": int(box.cls.item()),
                        "class_name": self.class_names[int(box.cls.item())] if int(box.cls.item()) < len(self.class_names) else "unknown",
                        "confidence": round(float(box.conf.item()), 4),
                        "bbox": {
                            "x1": round(float(box.xyxy[0][0].item()), 2),
                            "y1": round(float(box.xyxy[0][1].item()), 2),
                            "x2": round(float(box.xyxy[0][2].item()), 2),
                            "y2": round(float(box.xyxy[0][3].item()), 2)
                        }
                    }
                    detections.append(detection)
            
            output = {
                "detections": detections,
                "count": len(detections)
            }
            outputs.append(output)
        
        return outputs
