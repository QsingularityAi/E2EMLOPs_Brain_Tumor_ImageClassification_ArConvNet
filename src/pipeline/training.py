"""Training pipeline for brain tumor classification model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
import mlflow
import mlflow.pytorch
from dataclasses import dataclass
import os
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    num_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    num_workers: int = 4
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_save_path: str = 'models'
    checkpoint_interval: int = 5
    early_stopping_patience: int = 10
    optimizer: str = 'adam'
    scheduler: Optional[str] = 'cosine'
    

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    config: TrainingConfig,
    experiment_name: str = "brain_tumor_classification"
) -> Tuple[nn.Module, Dict]:
    """
    Train the brain tumor classification model.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
        config: Training configuration
        experiment_name: MLflow experiment name
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Setup MLflow
    mlflow.set_experiment(experiment_name)
    
    # Configure MLflow to use only remote tracking (no local artifacts)
    import os as mlflow_os
    mlflow_os.environ['MLFLOW_TRACKING_URI'] = mlflow.get_tracking_uri()
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            'num_epochs': config.num_epochs,
            'batch_size': config.batch_size,
            'learning_rate': config.learning_rate,
            'optimizer': config.optimizer,
            'device': config.device
        })
        
        # Move model to device
        device = torch.device(config.device)
        model = model.to(device)
        
        # Setup optimizer
        if config.optimizer == 'adam':
            optimizer = optim.Adam(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == 'sgd':
            optimizer = optim.SGD(
                model.parameters(),
                lr=config.learning_rate,
                momentum=0.9,
                weight_decay=config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer}")
        
        # Setup scheduler
        scheduler = None
        if config.scheduler == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=config.num_epochs
            )
        elif config.scheduler == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=10,
                gamma=0.1
            )
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Early stopping
        early_stopping = EarlyStopping(patience=config.early_stopping_patience)
        
        # Create model directory
        os.makedirs(config.model_save_path, exist_ok=True)
        best_val_acc = 0.0
        
        logger.info(f"Starting training on {device}")
        
        for epoch in range(config.num_epochs):
            start_time = time.time()
            
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(device), labels.to(device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                # Log batch metrics periodically
                if batch_idx % 10 == 0:
                    logger.info(
                        f"Epoch [{epoch+1}/{config.num_epochs}] "
                        f"Batch [{batch_idx}/{len(train_loader)}] "
                        f"Loss: {loss.item():.4f}"
                    )
            
            # Calculate epoch metrics
            epoch_train_loss = train_loss / len(train_loader)
            epoch_train_acc = train_correct / train_total
            
            history['train_loss'].append(epoch_train_loss)
            history['train_acc'].append(epoch_train_acc)
            
            # Validation phase
            if val_loader is not None:
                val_loss, val_acc = validate(model, val_loader, criterion, device)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                # Check for early stopping
                if early_stopping(val_loss):
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
                
                # Save best model
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    model_path = os.path.join(config.model_save_path, 'best_model.pth')
                    torch.save(model.state_dict(), model_path)
                    
                    # Log model path as parameter for reference
                    try:
                        mlflow.log_param("best_model_path", model_path)
                    except Exception:
                        pass
                    
                    # Log artifact to MLflow with error handling (silent)
                    try:
                        mlflow.log_artifact(model_path)
                    except Exception:
                        # Silently skip artifact upload if it fails
                        # Model is still saved locally at model_path
                        pass
                    
                    logger.info(f"Best model saved with val_acc: {val_acc:.4f}")
            
            # Update learning rate
            if scheduler is not None:
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
                history['learning_rates'].append(current_lr)
            else:
                history['learning_rates'].append(config.learning_rate)
            
            # Log metrics to MLflow
            mlflow.log_metrics({
                'train_loss': epoch_train_loss,
                'train_acc': epoch_train_acc,
                'val_loss': history['val_loss'][-1] if val_loader else 0,
                'val_acc': history['val_acc'][-1] if val_loader else 0,
                'learning_rate': history['learning_rates'][-1]
            }, step=epoch)
            
            # Save checkpoint
            if (epoch + 1) % config.checkpoint_interval == 0:
                checkpoint_path = os.path.join(
                    config.model_save_path,
                    f'checkpoint_epoch_{epoch+1}.pth'
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': epoch_train_loss,
                    'train_acc': epoch_train_acc
                }, checkpoint_path)
            
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch [{epoch+1}/{config.num_epochs}] "
                f"Time: {epoch_time:.2f}s "
                f"Train Loss: {epoch_train_loss:.4f} "
                f"Train Acc: {epoch_train_acc:.4f} "
                f"Val Loss: {history['val_loss'][-1] if val_loader else 0:.4f} "
                f"Val Acc: {history['val_acc'][-1] if val_loader else 0:.4f}"
            )
        
        # Save final model
        final_model_path = os.path.join(config.model_save_path, 'final_model.pth')
        torch.save(model.state_dict(), final_model_path)
        
        # Log model to MLflow (handle compatibility issues with older MLflow versions)
        try:
            mlflow.pytorch.log_model(model, "model")
        except Exception as e:
            logger.warning(f"Failed to log model to MLflow: {e}")
            logger.info("Model saved locally but not logged to MLflow registry")
        
        logger.info("Training completed")
        
    return model, history


def validate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    Validate the model.
    
    Args:
        model: PyTorch model
        data_loader: Validation data loader
        criterion: Loss function
        device: Device to use
        
    Returns:
        Tuple of (loss, accuracy)
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = val_loss / len(data_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def save_model(model: nn.Module, path: str, metadata: Optional[Dict] = None):
    """
    Save model with metadata.
    
    Args:
        model: PyTorch model
        path: Path to save model
        metadata: Additional metadata to save
    """
    save_dict = {
        'model_state_dict': model.state_dict(),
        'metadata': metadata or {}
    }
    torch.save(save_dict, path)
    logger.info(f"Model saved to {path}")
