"""Tests for data processing utilities."""

import pytest
import pandas as pd
import numpy as np
from PIL import Image
import tempfile
import os
from src.data.preprocessing import validate_data, get_dataset_statistics, clean_dataset
from src.data.augmentation import get_train_transforms, get_test_transforms


class TestDataValidation:
    """Test data validation functions."""
    
    def test_validate_empty_dataframe(self):
        """Test validation of empty DataFrame."""
        df = pd.DataFrame()
        is_valid, errors = validate_data(df)
        
        assert not is_valid
        assert len(errors) > 0
    
    def test_validate_missing_columns(self):
        """Test validation with missing columns."""
        df = pd.DataFrame({'image_path': ['/path/to/img.jpg']})
        is_valid, errors = validate_data(df)
        
        assert not is_valid
        assert any('Missing columns' in err for err in errors)
    
    def test_validate_invalid_labels(self):
        """Test validation with invalid labels."""
        df = pd.DataFrame({
            'image_path': ['/path/to/img.jpg'],
            'label': ['invalid_label']
        })
        is_valid, errors = validate_data(df)
        
        assert not is_valid
        assert any('Invalid labels' in err for err in errors)
    
    def test_dataset_statistics(self):
        """Test dataset statistics calculation."""
        df = pd.DataFrame({
            'image_path': ['/path1.jpg', '/path2.jpg', '/path3.jpg', '/path4.jpg'],
            'label': ['glioma', 'glioma', 'meningioma', 'pituitary']
        })
        
        stats = get_dataset_statistics(df)
        
        assert stats['total_images'] == 4
        assert stats['num_classes'] == 3
        assert stats['class_distribution']['glioma'] == 2
    
    def test_clean_dataset(self):
        """Test dataset cleaning."""
        df = pd.DataFrame({
            'image_path': ['/path1.jpg', '/path2.jpg', '/path2.jpg', '/path3.jpg'],
            'label': ['glioma', 'meningioma', 'meningioma', None]
        })
        
        cleaned_df = clean_dataset(df)
        
        # Should remove duplicates and nulls
        assert len(cleaned_df) < len(df)
        assert cleaned_df.isnull().sum().sum() == 0


class TestDataAugmentation:
    """Test data augmentation transforms."""
    
    def test_train_transforms(self):
        """Test training transforms."""
        transform = get_train_transforms(image_size=224)
        
        # Create dummy image
        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        
        # Apply transform
        transformed = transform(img)
        
        assert transformed.shape == (3, 224, 224)
        assert transformed.dtype == torch.float32
    
    def test_test_transforms(self):
        """Test test transforms."""
        transform = get_test_transforms(image_size=224)
        
        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        transformed = transform(img)
        
        assert transformed.shape == (3, 224, 224)
    
    def test_transforms_consistency(self):
        """Test that test transforms are consistent."""
        transform = get_test_transforms(image_size=224)
        
        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        
        # Apply transform twice
        out1 = transform(img)
        out2 = transform(img)
        
        # Should produce identical results
        assert torch.allclose(out1, out2)


# Import torch after conditional
import torch
