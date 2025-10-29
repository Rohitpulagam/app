from fastapi import FastAPI, APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict
import uuid
from datetime import datetime, timezone
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import io
import base64
import numpy as np

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Emotion classes
EMOTION_CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Image preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Global model storage
loaded_models = {}

def load_models():
    """Load all three pretrained models"""
    models_dir = ROOT_DIR / 'models'
    
    if not models_dir.exists():
        logger.warning(f"Models directory not found: {models_dir}. Please create it and add model files.")
        return
    
    try:
        # Load MobileNetV3
        mobilenet_path = models_dir / 'mobilenetv3_emotion_best.pth'
        if mobilenet_path.exists():
            mobilenet = models.mobilenet_v3_large(weights=None)
            in_features = mobilenet.classifier[3].in_features
            mobilenet.classifier[3] = nn.Linear(in_features, 7)
            mobilenet.load_state_dict(torch.load(mobilenet_path, map_location=device))
            mobilenet.to(device)
            mobilenet.eval()
            loaded_models['mobilenet'] = mobilenet
            logger.info("✓ MobileNetV3 loaded successfully")
        else:
            logger.warning(f"MobileNetV3 model not found at {mobilenet_path}")
        
        # Load ResNet-50
        resnet_path = models_dir / 'resnet_best.pth'
        if resnet_path.exists():
            resnet = models.resnet50(weights=None)
            in_features = resnet.fc.in_features
            resnet.fc = nn.Linear(in_features, 7)
            resnet.load_state_dict(torch.load(resnet_path, map_location=device))
            resnet.to(device)
            resnet.eval()
            loaded_models['resnet'] = resnet
            logger.info("✓ ResNet-50 loaded successfully")
        else:
            logger.warning(f"ResNet model not found at {resnet_path}")
        
        # Load EfficientNet-B0
        efficientnet_path = models_dir / 'efficientnet_best.pth'
        if efficientnet_path.exists():
            efficientnet = models.efficientnet_b0(weights=None)
            in_features = efficientnet.classifier[1].in_features
            efficientnet.classifier[1] = nn.Linear(in_features, 7)
            efficientnet.load_state_dict(torch.load(efficientnet_path, map_location=device))
            efficientnet.to(device)
            efficientnet.eval()
            loaded_models['efficientnet'] = efficientnet
            logger.info("✓ EfficientNet-B0 loaded successfully")
        else:
            logger.warning(f"EfficientNet model not found at {efficientnet_path}")
        
        if not loaded_models:
            logger.error("No models were loaded. Please check model files.")
    except Exception as e:
        logger.error(f"Error loading models: {e}")

def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess image for model input"""
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply preprocessing
    img_tensor = preprocess(image)
    return img_tensor.unsqueeze(0)  # Add batch dimension

def predict_with_models(img_tensor: torch.Tensor) -> Dict:
    """Run prediction with all models and compute ensemble"""
    if not loaded_models:
        raise HTTPException(status_code=503, detail="Models not loaded. Please add model files to /app/backend/models/")
    
    img_tensor = img_tensor.to(device)
    results = {}
    all_probs = []
    
    with torch.no_grad():
        for model_name, model in loaded_models.items():
            output = model(img_tensor)
            probs = F.softmax(output, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()
            
            results[model_name] = {
                'emotion': EMOTION_CLASSES[pred_idx],
                'confidence': float(confidence),
                'probabilities': {EMOTION_CLASSES[i]: float(probs[0][i].item()) for i in range(7)}
            }
            all_probs.append(probs)
    
    # Ensemble prediction (average probabilities)
    if all_probs:
        avg_probs = torch.stack(all_probs).mean(dim=0)
        ensemble_idx = torch.argmax(avg_probs, dim=1).item()
        ensemble_confidence = avg_probs[0][ensemble_idx].item()
        
        results['ensemble'] = {
            'emotion': EMOTION_CLASSES[ensemble_idx],
            'confidence': float(ensemble_confidence),
            'probabilities': {EMOTION_CLASSES[i]: float(avg_probs[0][i].item()) for i in range(7)}
        }
    
    return results

# Define Models
class StatusCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str

class PredictionRequest(BaseModel):
    image_data: str  # Base64 encoded image

# Routes
@api_router.get("/")
async def root():
    return {"message": "Facial Emotion Recognition API", "device": str(device), "models_loaded": len(loaded_models)}

@api_router.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    """Predict emotion from uploaded image"""
    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Preprocess and predict
        img_tensor = preprocess_image(image)
        predictions = predict_with_models(img_tensor)
        
        return JSONResponse(content={"success": True, "predictions": predictions})
    except Exception as e:
        logger.error(f"Error in predict_image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict-frame")
async def predict_frame(request: PredictionRequest):
    """Predict emotion from base64 encoded frame (for webcam)"""
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_data.split(',')[1] if ',' in request.image_data else request.image_data)
        image = Image.open(io.BytesIO(image_data))
        
        # Preprocess and predict
        img_tensor = preprocess_image(image)
        predictions = predict_with_models(img_tensor)
        
        return JSONResponse(content={"success": True, "predictions": predictions})
    except Exception as e:
        logger.error(f"Error in predict_frame: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/models-status")
async def models_status():
    """Check which models are loaded"""
    return {
        "device": str(device),
        "models_loaded": list(loaded_models.keys()),
        "total_models": len(loaded_models)
    }

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.model_dump()
    status_obj = StatusCheck(**status_dict)
    
    doc = status_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.status_checks.insert_one(doc)
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find({}, {"_id": 0}).to_list(1000)
    
    for check in status_checks:
        if isinstance(check['timestamp'], str):
            check['timestamp'] = datetime.fromisoformat(check['timestamp'])
    
    return status_checks

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up application...")
    load_models()

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()