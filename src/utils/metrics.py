"""Metrics tracking and monitoring utilities."""

from prometheus_client import Counter, Histogram, Gauge, generate_latest, REGISTRY
from typing import Dict, Optional, Any
import time
import json
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Track and export metrics for monitoring."""
    
    def __init__(self, namespace: str = 'brain_tumor'):
        """
        Initialize metrics tracker.
        
        Args:
            namespace: Namespace prefix for metrics
        """
        self.namespace = namespace
        
        # Prediction metrics
        self.prediction_counter = Counter(
            f'{namespace}_predictions_total',
            'Total number of predictions made',
            ['model', 'class']
        )
        
        self.prediction_latency = Histogram(
            f'{namespace}_prediction_latency_seconds',
            'Prediction latency in seconds',
            ['model']
        )
        
        self.prediction_confidence = Histogram(
            f'{namespace}_prediction_confidence',
            'Prediction confidence scores',
            ['model', 'class'],
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
        )
        
        # Model performance metrics
        self.model_accuracy = Gauge(
            f'{namespace}_model_accuracy',
            'Model accuracy',
            ['model', 'dataset']
        )
        
        self.model_loss = Gauge(
            f'{namespace}_model_loss',
            'Model loss',
            ['model', 'dataset']
        )
        
        # Error tracking
        self.error_counter = Counter(
            f'{namespace}_errors_total',
            'Total number of errors',
            ['error_type']
        )
        
        # API metrics
        self.api_requests = Counter(
            f'{namespace}_api_requests_total',
            'Total API requests',
            ['endpoint', 'method', 'status']
        )
        
        self.api_latency = Histogram(
            f'{namespace}_api_latency_seconds',
            'API request latency',
            ['endpoint', 'method']
        )
        
        # Data metrics
        self.data_processed = Counter(
            f'{namespace}_data_processed_total',
            'Total data samples processed',
            ['stage', 'status']
        )
        
        # Training metrics
        self.training_epoch = Gauge(
            f'{namespace}_training_epoch',
            'Current training epoch',
            ['model']
        )
        
        self.training_samples = Counter(
            f'{namespace}_training_samples_total',
            'Total training samples processed',
            ['model']
        )
        
        logger.info(f"Initialized MetricsTracker with namespace: {namespace}")
    
    def record_prediction(
        self,
        predicted_class: str,
        confidence: float,
        latency: float,
        model_name: str = 'arconvnet'
    ):
        """
        Record a prediction.
        
        Args:
            predicted_class: Predicted class name
            confidence: Prediction confidence
            latency: Prediction latency in seconds
            model_name: Name of the model
        """
        self.prediction_counter.labels(model=model_name, class_name=predicted_class).inc()
        self.prediction_latency.labels(model=model_name).observe(latency)
        self.prediction_confidence.labels(
            model=model_name,
            class_name=predicted_class
        ).observe(confidence)
    
    def record_model_metrics(
        self,
        model_name: str,
        accuracy: float,
        loss: float,
        dataset: str = 'test'
    ):
        """
        Record model performance metrics.
        
        Args:
            model_name: Name of the model
            accuracy: Model accuracy
            loss: Model loss
            dataset: Dataset name (train/val/test)
        """
        self.model_accuracy.labels(model=model_name, dataset=dataset).set(accuracy)
        self.model_loss.labels(model=model_name, dataset=dataset).set(loss)
    
    def record_error(self, error_type: str):
        """
        Record an error.
        
        Args:
            error_type: Type of error
        """
        self.error_counter.labels(error_type=error_type).inc()
    
    def record_api_request(
        self,
        endpoint: str,
        method: str,
        status: int,
        latency: float
    ):
        """
        Record an API request.
        
        Args:
            endpoint: API endpoint
            method: HTTP method
            status: HTTP status code
            latency: Request latency in seconds
        """
        self.api_requests.labels(
            endpoint=endpoint,
            method=method,
            status=str(status)
        ).inc()
        self.api_latency.labels(endpoint=endpoint, method=method).observe(latency)
    
    def record_data_processing(self, stage: str, status: str = 'success'):
        """
        Record data processing.
        
        Args:
            stage: Processing stage (validation/preprocessing/augmentation)
            status: Processing status (success/failure)
        """
        self.data_processed.labels(stage=stage, status=status).inc()
    
    def record_training_progress(self, model_name: str, epoch: int, samples: int):
        """
        Record training progress.
        
        Args:
            model_name: Name of the model
            epoch: Current epoch
            samples: Number of samples processed
        """
        self.training_epoch.labels(model=model_name).set(epoch)
        self.training_samples.labels(model=model_name).inc(samples)
    
    def get_metrics(self) -> bytes:
        """
        Get metrics in Prometheus format.
        
        Returns:
            Metrics as bytes
        """
        return generate_latest(REGISTRY)


class PerformanceTimer:
    """Context manager for timing code execution."""
    
    def __init__(self, name: str = "operation", logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger or logging.getLogger(__name__)
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start_time
        self.logger.info(f"{self.name} took {self.elapsed:.4f} seconds")


class MetricsLogger:
    """Log metrics to file for offline analysis."""
    
    def __init__(self, log_file: str = 'metrics.jsonl'):
        self.log_file = log_file
    
    def log(self, metrics: Dict[str, Any]):
        """
        Log metrics to file.
        
        Args:
            metrics: Dictionary of metrics
        """
        metrics['timestamp'] = datetime.now().isoformat()
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')
    
    def log_prediction(
        self,
        input_id: str,
        predicted_class: str,
        confidence: float,
        latency: float,
        true_label: Optional[str] = None
    ):
        """Log prediction metrics."""
        metrics = {
            'type': 'prediction',
            'input_id': input_id,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'latency_ms': latency * 1000,
        }
        
        if true_label:
            metrics['true_label'] = true_label
            metrics['correct'] = predicted_class == true_label
        
        self.log(metrics)
    
    def log_training_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: Optional[float] = None,
        val_acc: Optional[float] = None
    ):
        """Log training epoch metrics."""
        metrics = {
            'type': 'training_epoch',
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc
        }
        
        if val_loss is not None:
            metrics['val_loss'] = val_loss
        if val_acc is not None:
            metrics['val_acc'] = val_acc
        
        self.log(metrics)


# Global metrics tracker instance
_metrics_tracker = None


def get_metrics_tracker() -> MetricsTracker:
    """Get global metrics tracker instance."""
    global _metrics_tracker
    if _metrics_tracker is None:
        _metrics_tracker = MetricsTracker()
    return _metrics_tracker
