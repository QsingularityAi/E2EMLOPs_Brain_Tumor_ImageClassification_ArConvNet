"""Data preprocessing and validation utilities."""

import os
import pandas as pd
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate dataset quality and integrity.
    
    Args:
        df: DataFrame with image_path and label columns
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check if DataFrame is empty
    if df.empty:
        errors.append("DataFrame is empty")
        return False, errors
    
    # Check required columns
    required_cols = ['image_path', 'label']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
        return False, errors
    
    # Check for null values
    null_counts = df.isnull().sum()
    if null_counts.any():
        errors.append(f"Null values found: {null_counts[null_counts > 0].to_dict()}")
    
    # Check for duplicates
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        logger.warning(f"Found {duplicate_count} duplicate rows")
    
    # Validate labels
    valid_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']  # Changed 'no_tumor' to 'notumor'
    invalid_labels = set(df['label'].unique()) - set(valid_labels)
    if invalid_labels:
        errors.append(f"Invalid labels found: {invalid_labels}")
    
    # Check if image files exist
    invalid_paths = []
    for path in df['image_path']:
        if not os.path.exists(path):
            invalid_paths.append(path)
    
    if invalid_paths:
        errors.append(f"Found {len(invalid_paths)} invalid image paths")
        if len(invalid_paths) <= 5:
            errors.append(f"Sample invalid paths: {invalid_paths}")
    
    # Check image readability
    corrupted_images = []
    sample_size = min(100, len(df))
    sample_indices = np.random.choice(len(df), sample_size, replace=False)
    
    for idx in sample_indices:
        img_path = df.iloc[idx]['image_path']
        try:
            img = Image.open(img_path)
            img.verify()  # Verify image integrity
        except Exception as e:
            corrupted_images.append(img_path)
    
    if corrupted_images:
        errors.append(f"Found {len(corrupted_images)} corrupted images in sample")
    
    is_valid = len(errors) == 0
    return is_valid, errors


def get_dataset_statistics(df: pd.DataFrame) -> Dict:
    """
    Calculate dataset statistics.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'total_images': len(df),
        'num_classes': df['label'].nunique(),
        'class_distribution': df['label'].value_counts().to_dict(),
        'duplicate_count': df.duplicated().sum(),
        'null_count': df.isnull().sum().sum()
    }
    
    # Check class balance
    class_counts = df['label'].value_counts()
    stats['max_class_count'] = class_counts.max()
    stats['min_class_count'] = class_counts.min()
    stats['imbalance_ratio'] = stats['max_class_count'] / stats['min_class_count']
    
    return stats


def preprocess_image(image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """
    Preprocess a single image.
    
    Args:
        image: PIL Image
        target_size: Target size for resizing
        
    Returns:
        Preprocessed PIL Image
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize
    image = image.resize(target_size, Image.LANCZOS)
    
    return image


def check_image_quality(image_path: str) -> Dict:
    """
    Check quality metrics of an image.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Dictionary with quality metrics
    """
    try:
        img = Image.open(image_path)
        img_array = np.array(img)
        
        quality = {
            'width': img.width,
            'height': img.height,
            'mode': img.mode,
            'format': img.format,
            'mean_brightness': np.mean(img_array),
            'std_brightness': np.std(img_array),
            'is_valid': True
        }
    except Exception as e:
        quality = {
            'is_valid': False,
            'error': str(e)
        }
    
    return quality


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset by removing invalid entries.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    # Remove duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    
    # Remove rows with null values
    df = df.dropna().reset_index(drop=True)
    
    # Remove rows with invalid labels
    valid_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']  # Changed 'no_tumor' to 'notumor'
    df = df[df['label'].isin(valid_labels)].reset_index(drop=True)
    
    # Remove rows with invalid paths
    df = df[df['image_path'].apply(os.path.exists)].reset_index(drop=True)
    
    logger.info(f"Cleaned dataset: {len(df)} images remaining")
    
    return df
