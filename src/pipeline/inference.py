"""Inference utilities for model deployment."""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from typing import Dict, Tuple, Optional
import logging
import time

logger = logging.getLogger(__name__)

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']  # Changed 'no_tumor' to 'notumor'


def load_model(
    model_class: type,
    model_path: str,
    device: Optional[str] = None,
    num_classes: int = 4
) -> nn.Module:
    """
    Load trained model from checkpoint.
    
    Args:
        model_class: Model class (e.g., ArConvNet)
        model_path: Path to model weights
        device: Device to load model on
        num_classes: Number of output classes
        
    Returns:
        Loaded model
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    device = torch.device(device)
    
    # Initialize model
    model = model_class(num_classes=num_classes)
    
    # Load weights
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded model from checkpoint at {model_path}")
        else:
            model.load_state_dict(checkpoint)
            logger.info(f"Loaded model weights from {model_path}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    model = model.to(device)
    model.eval()
    
    return model


def predict(
    model: nn.Module,
    image: Image.Image,
    transform,
    device: Optional[torch.device] = None,
    return_probs: bool = True
) -> Dict:
    """
    Make prediction on a single image.
    
    Args:
        model: Trained model
        image: PIL Image
        transform: Preprocessing transform
        device: Device for inference
        return_probs: Whether to return all class probabilities
        
    Returns:
        Dictionary with prediction results
    """
    if device is None:
        device = next(model.parameters()).device
    
    start_time = time.time()
    
    # Preprocess image
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    inference_time = time.time() - start_time
    
    result = {
        'predicted_class': CLASS_NAMES[predicted_class],
        'predicted_class_idx': predicted_class,
        'confidence': confidence,
        'inference_time_ms': inference_time * 1000
    }
    
    if return_probs:
        result['probabilities'] = {
            class_name: prob.item() 
            for class_name, prob in zip(CLASS_NAMES, probabilities[0])
        }
    
    return result


def batch_predict(
    model: nn.Module,
    images: list,
    transform,
    device: Optional[torch.device] = None,
    batch_size: int = 32
) -> list:
    """
    Make predictions on a batch of images.
    
    Args:
        model: Trained model
        images: List of PIL Images
        transform: Preprocessing transform
        device: Device for inference
        batch_size: Batch size for inference
        
    Returns:
        List of prediction dictionaries
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    results = []
    
    # Process in batches
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i + batch_size]
        
        # Preprocess batch
        batch_tensors = torch.stack([
            transform(img) for img in batch_images
        ]).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(batch_tensors)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            predicted_classes = torch.argmax(probabilities, dim=1)
        
        # Process results
        for idx, (pred_class, probs) in enumerate(zip(predicted_classes, probabilities)):
            pred_class = pred_class.item()
            confidence = probs[pred_class].item()
            
            result = {
                'predicted_class': CLASS_NAMES[pred_class],
                'predicted_class_idx': pred_class,
                'confidence': confidence,
                'probabilities': {
                    class_name: prob.item() 
                    for class_name, prob in zip(CLASS_NAMES, probs)
                }
            }
            results.append(result)
    
    return results


def predict_with_ensemble(
    models: list,
    image: Image.Image,
    transform,
    device: Optional[torch.device] = None
) -> Dict:
    """
    Make prediction using ensemble of models.
    
    Args:
        models: List of trained models
        image: PIL Image
        transform: Preprocessing transform
        device: Device for inference
        
    Returns:
        Dictionary with ensemble prediction
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Preprocess image
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Collect predictions from all models
    all_probs = []
    
    for model in models:
        model.eval()
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            all_probs.append(probabilities)
    
    # Average probabilities
    avg_probs = torch.stack(all_probs).mean(dim=0)
    predicted_class = torch.argmax(avg_probs, dim=1).item()
    confidence = avg_probs[0][predicted_class].item()
    
    result = {
        'predicted_class': CLASS_NAMES[predicted_class],
        'predicted_class_idx': predicted_class,
        'confidence': confidence,
        'probabilities': {
            class_name: prob.item() 
            for class_name, prob in zip(CLASS_NAMES, avg_probs[0])
        },
        'ensemble_size': len(models)
    }
    
    return result


def optimize_model_for_inference(model: nn.Module) -> nn.Module:
    """
    Optimize model for faster inference.
    
    Args:
        model: PyTorch model
        
    Returns:
        Optimized model
    """
    model.eval()
    
    # Fuse batch norm and conv layers
    try:
        model = torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']])
    except:
        logger.warning("Could not fuse modules")
    
    # Convert to eval mode and freeze
    for param in model.parameters():
        param.requires_grad = False
    
    return model


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str = 'cpu'
):
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_shape: Input tensor shape (batch, channels, height, width)
        device: Device to use for export
    """
    model.eval()
    model = model.to(device)
    
    dummy_input = torch.randn(input_shape).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    logger.info(f"Model exported to ONNX format: {output_path}")
