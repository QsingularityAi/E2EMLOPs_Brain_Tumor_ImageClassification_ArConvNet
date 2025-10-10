"""Logging utilities for the ML pipeline."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime
import os


def setup_logger(
    name: str = 'brain_tumor_classification',
    log_level: str = 'INFO',
    log_dir: Optional[str] = 'logs',
    log_to_file: bool = True,
    log_to_console: bool = True
) -> logging.Logger:
    """
    Setup logger with file and console handlers.
    
    Args:
        name: Logger name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory to save log files
        log_to_file: Whether to log to file
        log_to_console: Whether to log to console
        
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_to_file and log_dir:
        # Create log directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Create log file with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = Path(log_dir) / f'{name}_{timestamp}.log'
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)  # Log everything to file
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to file: {log_file}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get existing logger or create a new one.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If logger has no handlers, set it up with defaults
    if not logger.handlers:
        logger = setup_logger(name)
    
    return logger


class LoggerContextManager:
    """Context manager for temporary logger configuration."""
    
    def __init__(self, logger: logging.Logger, level: str):
        self.logger = logger
        self.level = level
        self.original_level = logger.level
    
    def __enter__(self):
        self.logger.setLevel(getattr(logging, self.level.upper()))
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.original_level)


def log_function_call(logger: logging.Logger):
    """Decorator to log function calls."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            logger.debug(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
            try:
                result = func(*args, **kwargs)
                logger.debug(f"{func.__name__} completed successfully")
                return result
            except Exception as e:
                logger.error(f"{func.__name__} failed with error: {e}", exc_info=True)
                raise
        return wrapper
    return decorator


def setup_mlflow_logger():
    """Setup logger for MLflow integration."""
    # Reduce MLflow logging verbosity
    logging.getLogger('mlflow').setLevel(logging.WARNING)
    logging.getLogger('mlflow.tracking').setLevel(logging.WARNING)
    logging.getLogger('mlflow.store').setLevel(logging.WARNING)


def setup_airflow_logger():
    """Setup logger for Airflow integration."""
    # Reduce Airflow logging verbosity
    logging.getLogger('airflow').setLevel(logging.WARNING)
    logging.getLogger('airflow.task').setLevel(logging.INFO)


# Global logger instance
_global_logger = None


def init_global_logger(**kwargs):
    """Initialize global logger."""
    global _global_logger
    _global_logger = setup_logger(**kwargs)
    return _global_logger


def get_global_logger() -> logging.Logger:
    """Get global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = setup_logger()
    return _global_logger
