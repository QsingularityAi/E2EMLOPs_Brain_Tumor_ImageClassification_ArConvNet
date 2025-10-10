"""Data augmentation transforms for brain tumor images."""

from torchvision import transforms
from typing import Optional


def get_train_transforms(
    image_size: int = 224,
    rotation_degrees: int = 15,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.2,
    hue: float = 0.1
):
    """
    Get training data augmentation transforms.
    
    Args:
        image_size: Target image size
        rotation_degrees: Max rotation angle
        brightness: Brightness jitter factor
        contrast: Contrast jitter factor
        saturation: Saturation jitter factor
        hue: Hue jitter factor
        
    Returns:
        torchvision Compose transform
    """
    return transforms.Compose([
        transforms.RandomRotation(rotation_degrees),
        transforms.RandomAdjustSharpness(sharpness_factor=1.2, p=0.5),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        ),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_test_transforms(image_size: int = 224):
    """
    Get test/validation data transforms (no augmentation).
    
    Args:
        image_size: Target image size
        
    Returns:
        torchvision Compose transform
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_inference_transform(image_size: int = 224):
    """
    Get inference transform for production deployment.
    
    Args:
        image_size: Target image size
        
    Returns:
        torchvision Compose transform
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_custom_transforms(config: dict):
    """
    Get custom transforms based on configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_transform, test_transform)
    """
    train_transform = get_train_transforms(
        image_size=config.get('image_size', 224),
        rotation_degrees=config.get('rotation_degrees', 15),
        brightness=config.get('brightness', 0.2),
        contrast=config.get('contrast', 0.2),
        saturation=config.get('saturation', 0.2),
        hue=config.get('hue', 0.1)
    )
    
    test_transform = get_test_transforms(
        image_size=config.get('image_size', 224)
    )
    
    return train_transform, test_transform
