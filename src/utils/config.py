"""Configuration management for the ML pipeline."""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import logging
import torch
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Main configuration class for the ML pipeline."""
    
    # Data configuration
    data_path: str = 'Brain_Tumor_RAWDataset/train'
    output_dir: str = 'outputs'
    model_dir: str = 'models'
    logs_dir: str = 'logs'
    
    # Model configuration
    model_name: str = 'ArConvNet'
    num_classes: int = 4
    input_size: int = 224
    
    # Training configuration
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    optimizer: str = 'adam'
    scheduler: Optional[str] = 'cosine'
    early_stopping_patience: int = 10
    
    # Data processing
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    num_workers: int = 4
    balance_dataset: bool = True
    augment_data: bool = True
    
    # Augmentation parameters
    rotation_degrees: int = 15
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.1
    
    # AWS configuration
    aws_region: str = 'us-east-1'
    s3_bucket: str = 'brain-tumor-classification-data'
    ecr_repository: str = 'brain-tumor-classification'
    
    # MLflow configuration
    mlflow_tracking_uri: str = 'http://localhost:5000'
    mlflow_experiment_name: str = 'brain_tumor_classification'
    
    # API configuration
    api_host: str = '0.0.0.0'
    api_port: int = 8000
    model_path: str = 'models/best_model.pth'
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9090
    
    # Logging
    log_level: str = 'INFO'
    
    # Device
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def __post_init__(self):
        """Create necessary directories."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_')
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, path: str):
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
        logger.info(f"Configuration saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {path}")
        return cls.from_dict(config_dict)


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file or environment variables.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Config object
    """
    if config_path and os.path.exists(config_path):
        return Config.load(config_path)
    
    # Load from environment variables
    config = Config()
    
    # Override with environment variables if they exist
    env_mappings = {
        'DATA_PATH': 'data_path',
        'MODEL_DIR': 'model_dir',
        'AWS_REGION': 'aws_region',
        'S3_BUCKET': 's3_bucket',
        'MLFLOW_TRACKING_URI': 'mlflow_tracking_uri',
        'BATCH_SIZE': ('batch_size', int),
        'NUM_EPOCHS': ('num_epochs', int),
        'LEARNING_RATE': ('learning_rate', float),
    }
    
    for env_var, config_attr in env_mappings.items():
        if env_var in os.environ:
            value = os.environ[env_var]
            
            # Handle type conversion
            if isinstance(config_attr, tuple):
                attr_name, attr_type = config_attr
                value = attr_type(value)
            else:
                attr_name = config_attr
            
            setattr(config, attr_name, value)
            logger.info(f"Loaded {attr_name} from environment: {value}")
    
    return config


# Import torch for device detection
try:
    import torch
except ImportError:
    # If torch is not available, default to CPU
    pass
