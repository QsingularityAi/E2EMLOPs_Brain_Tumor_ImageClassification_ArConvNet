"""Model evaluation utilities."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import logging
import json
import os

logger = logging.getLogger(__name__)

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']  # Changed 'no_tumor' to 'notumor'


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    save_dir: str = 'evaluation_results'
) -> Dict:
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained PyTorch model
        data_loader: Test data loader
        device: Device to use for inference
        save_dir: Directory to save evaluation results
        
    Returns:
        Dictionary containing evaluation metrics
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    model = model.to(device)
    
    y_true = []
    y_pred = []
    y_probs = []
    
    logger.info("Starting model evaluation...")
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_probs.extend(probabilities.cpu().numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)
    
    # Calculate metrics
    metrics = generate_metrics(y_true, y_pred, y_probs)
    
    # Generate visualizations
    plot_confusion_matrix(y_true, y_pred, save_dir)
    plot_roc_curves(y_true, y_probs, save_dir)
    
    # Save metrics to file
    metrics_path = os.path.join(save_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    # Save classification report
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    report_path = os.path.join(save_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    
    logger.info(f"Evaluation completed. Results saved to {save_dir}")
    logger.info(f"\nClassification Report:\n{report}")
    
    return metrics


def generate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray) -> Dict:
    """
    Generate comprehensive evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_probs: Prediction probabilities
        
    Returns:
        Dictionary of metrics
    """
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2, 3]
    )
    
    # Macro and weighted averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    # ROC AUC (one-vs-rest)
    try:
        roc_auc_ovr = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')
    except:
        roc_auc_ovr = 0.0
    
    metrics = {
        'accuracy': float(accuracy),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_macro': float(f1_macro),
        'precision_weighted': float(precision_weighted),
        'recall_weighted': float(recall_weighted),
        'f1_weighted': float(f1_weighted),
        'roc_auc_ovr': float(roc_auc_ovr),
        'per_class_metrics': {}
    }
    
    # Per-class metrics
    for idx, class_name in enumerate(CLASS_NAMES):
        metrics['per_class_metrics'][class_name] = {
            'precision': float(precision[idx]),
            'recall': float(recall[idx]),
            'f1': float(f1[idx]),
            'support': int(support[idx])
        }
    
    return metrics


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_dir: Directory to save plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={'label': 'Count'}
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_roc_curves(y_true: np.ndarray, y_probs: np.ndarray, save_dir: str):
    """
    Plot ROC curves for each class.
    
    Args:
        y_true: True labels
        y_probs: Prediction probabilities
        save_dir: Directory to save plot
    """
    plt.figure(figsize=(10, 8))
    
    for i, class_name in enumerate(CLASS_NAMES):
        # One-vs-rest approach
        y_true_binary = (y_true == i).astype(int)
        y_scores = y_probs[:, i]
        
        try:
            fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
            auc_score = roc_auc_score(y_true_binary, y_scores)
            plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc_score:.3f})', linewidth=2)
        except:
            logger.warning(f"Could not compute ROC curve for {class_name}")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - One-vs-Rest', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'roc_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"ROC curves saved to {save_path}")


def plot_training_history(history: Dict, save_dir: str = 'evaluation_results'):
    """
    Plot training history curves.
    
    Args:
        history: Training history dictionary
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Training Loss', linewidth=2)
    if 'val_loss' in history and history['val_loss']:
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Training Accuracy', linewidth=2)
    if 'val_acc' in history and history['val_acc']:
        axes[1].plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training history plot saved to {save_path}")


def calculate_model_size(model: nn.Module) -> Dict:
    """
    Calculate model size and parameter count.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with model size information
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'size_mb': size_mb,
        'num_parameters': num_params,
        'num_trainable_parameters': num_trainable
    }
