from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import io
import numpy as np
from src.model.arconvnet import ArConvNet
from src.utils.metrics import get_metrics_tracker, PerformanceTimer
from src.utils.logger import setup_logger
import os
import time

# Setup logger
logger = setup_logger('api')

# Initialize FastAPI app
app = FastAPI(
    title="Brain Tumor Classification API",
    version="1.0.0",
    description="API for brain tumor classification using ArConvNet"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize metrics tracker
metrics_tracker = get_metrics_tracker()

# Load model
MODEL_PATH = os.getenv("MODEL_PATH", "models/brain_tumor_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    model = ArConvNet(num_classes=4)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Could not load model: {e}")
    model = None

# Class labels
LABEL_MAP = {0: 'glioma', 1: 'meningioma', 2: 'notumor', 3: 'pituitary'}  # Changed 'no_tumor' to 'notumor'

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.get("/")
async def root():
    """Root endpoint"""
    metrics_tracker.record_api_request("/", "GET", 200, 0)
    return {
        "message": "Brain Tumor Classification API",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    start_time = time.time()
    
    health_status = {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "device": str(device),
        "timestamp": time.time()
    }
    
    latency = time.time() - start_time
    status_code = 200 if model is not None else 500
    metrics_tracker.record_api_request("/health", "GET", status_code, latency)
    
    return health_status

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    try:
        metrics_data = metrics_tracker.get_metrics()
        return Response(content=metrics_data, media_type="text/plain")
    except Exception as e:
        logger.error(f"Error generating metrics: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate metrics")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict brain tumor type from image.
    
    Args:
        file: Uploaded image file
        
    Returns:
        Prediction results with confidence scores
    """
    start_time = time.time()
    
    if model is None:
        metrics_tracker.record_error("model_not_loaded")
        metrics_tracker.record_api_request("/predict", "POST", 500, time.time() - start_time)
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Read and validate image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Preprocess
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with PerformanceTimer("inference", logger) as timer:
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
        
        inference_time = timer.elapsed
        
        # Record metrics
        predicted_label = LABEL_MAP[predicted_class]
        metrics_tracker.record_prediction(
            predicted_class=predicted_label,
            confidence=confidence,
            latency=inference_time,
            model_name="arconvnet"
        )
        
        # Prepare response
        response = {
            "prediction": predicted_label,
            "confidence": confidence,
            "inference_time_ms": inference_time * 1000,
            "probabilities": {
                label: prob.item() 
                for label, prob in zip(LABEL_MAP.values(), probabilities[0])
            }
        }
        
        # Record API metrics
        request_time = time.time() - start_time
        metrics_tracker.record_api_request("/predict", "POST", 200, request_time)
        
        logger.info(
            f"Prediction: {predicted_label}, "
            f"Confidence: {confidence:.4f}, "
            f"Time: {inference_time*1000:.2f}ms"
        )
        
        return response

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        metrics_tracker.record_error("prediction_failed")
        request_time = time.time() - start_time
        metrics_tracker.record_api_request("/predict", "POST", 500, request_time)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Batch prediction for multiple images.
    
    Args:
        files: List of uploaded image files
        
    Returns:
        List of prediction results
    """
    start_time = time.time()
    
    if model is None:
        metrics_tracker.record_error("model_not_loaded")
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        image_tensors = []
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            image_tensors.append(transform(image))

        image_batch = torch.stack(image_tensors).to(device)

        with PerformanceTimer("inference_batch", logger) as timer:
            with torch.no_grad():
                outputs = model(image_batch)
                probabilities = F.softmax(outputs, dim=1)
                predicted_classes = torch.argmax(probabilities, dim=1)

        inference_time = timer.elapsed

        results = []
        for i, (pred_class, probs) in enumerate(zip(predicted_classes, probabilities)):
            predicted_label = LABEL_MAP[pred_class.item()]
            confidence = probs[pred_class].item()
            
            results.append({
                "filename": files[i].filename,
                "prediction": predicted_label,
                "confidence": confidence,
                "probabilities": {
                    label: prob.item() 
                    for label, prob in zip(LABEL_MAP.values(), probs)
                }
            })
            
            # Record metrics for each prediction
            metrics_tracker.record_prediction(
                predicted_class=predicted_label,
                confidence=confidence,
                latency=inference_time / len(files),
                model_name="arconvnet"
            )
        
        request_time = time.time() - start_time
        metrics_tracker.record_api_request("/predict/batch", "POST", 200, request_time)
        
        return {"results": results, "total_time_ms": request_time * 1000}
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}", exc_info=True)
        metrics_tracker.record_error("batch_prediction_failed")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        info = {
            "model_name": "ArConvNet",
            "num_classes": 4,
            "classes": list(LABEL_MAP.values()),
            "total_parameters": num_params,
            "trainable_parameters": num_trainable,
            "device": str(device),
            "model_path": MODEL_PATH
        }
        
        return info
    
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model info")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
