"""Data loader for brain tumor classification dataset."""

import os
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class BrainTumorDataset(Dataset):
    """PyTorch Dataset for brain tumor images."""
    
    def __init__(self, df: pd.DataFrame, transform=None):
        """
        Initialize the dataset.
        
        Args:
            df: DataFrame with 'image_path' and 'label' columns
            transform: torchvision transforms to apply
        """
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.label_map = {
            'glioma': 0, 
            'meningioma': 1, 
            'notumor': 2,  # Changed from 'no_tumor' to match dataset folder name
            'pituitary': 3
        }
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple:
        img_path = self.df.iloc[idx]['image_path']
        label_str = self.df.iloc[idx]['label']
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return blank image if loading fails
            image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        
        if self.transform:
            image = self.transform(image)
        
        label = self.label_map[label_str]
        return image, label


def load_dataset(root_path: str) -> pd.DataFrame:
    """
    Load brain tumor dataset from directory structure.
    
    Args:
        root_path: Path to root directory containing class folders
        
    Returns:
        DataFrame with image_path and label columns
    """
    image_paths = []
    labels = []
    
    for label in os.listdir(root_path):
        label_path = os.path.join(root_path, label)
        if os.path.isdir(label_path):
            for img_file in os.listdir(label_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(label_path, img_file))
                    labels.append(label)
    
    df = pd.DataFrame({'image_path': image_paths, 'label': labels})
    return df


def balance_dataset(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """
    Balance dataset by oversampling to match the largest class.
    
    Args:
        df: Input DataFrame
        random_state: Random seed for reproducibility
        
    Returns:
        Balanced DataFrame
    """
    max_samples = df['label'].value_counts().max()
    balanced_df = df.groupby('label', group_keys=False).apply(
        lambda x: x.sample(n=max_samples, replace=True, random_state=random_state)
    ).reset_index(drop=True)
    
    return balanced_df[['image_path', 'label']]


def create_dataloaders(
    df: pd.DataFrame,
    train_transform,
    test_transform,
    batch_size: int = 32,
    test_size: float = 0.2,
    num_workers: int = 4,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders.
    
    Args:
        df: Input DataFrame
        train_transform: Transforms for training data
        test_transform: Transforms for test data
        batch_size: Batch size for DataLoaders
        test_size: Proportion of data for testing
        num_workers: Number of worker processes
        random_state: Random seed
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Split data
    train_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df['label'], 
        random_state=random_state
    )
    
    # Create datasets
    train_dataset = BrainTumorDataset(train_df, transform=train_transform)
    test_dataset = BrainTumorDataset(test_df, transform=test_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def merge_images(df: pd.DataFrame, num_merges: int, output_dir: str = 'merged_images') -> pd.DataFrame:
    """
    Create synthetic images by averaging pairs of images from same class.
    
    Args:
        df: Input DataFrame
        num_merges: Number of merged images to create
        output_dir: Directory to save merged images
        
    Returns:
        DataFrame with original + merged images
    """
    from torchvision import transforms
    
    os.makedirs(output_dir, exist_ok=True)
    
    merged_images_paths = []
    merged_labels = []
    
    groups = df.groupby('label')
    resize_transform = transforms.Resize((224, 224))
    
    for i in range(num_merges):
        label = np.random.choice(['glioma', 'meningioma', 'notumor', 'pituitary'])  # Changed 'no_tumor' to 'notumor'
        group = groups.get_group(label)
        
        idx1, idx2 = np.random.randint(len(group), size=2)
        img1_path = group.iloc[idx1]['image_path']
        img2_path = group.iloc[idx2]['image_path']
        
        try:
            img1 = Image.open(img1_path).convert('RGB')
            img2 = Image.open(img2_path).convert('RGB')
            
            img1 = resize_transform(img1)
            img2 = resize_transform(img2)
            
            img1 = np.array(img1)
            img2 = np.array(img2)
            
            merged = (img1.astype(float) + img2.astype(float)) / 2
            merged = merged.astype(np.uint8)
            
            merged_path = os.path.join(output_dir, f'merged_{i}.jpg')
            Image.fromarray(merged).save(merged_path)
            
            merged_images_paths.append(merged_path)
            merged_labels.append(label)
        except Exception as e:
            print(f"Error merging images {img1_path} and {img2_path}: {e}")
            continue
    
    merged_df = pd.DataFrame({'image_path': merged_images_paths, 'label': merged_labels})
    return pd.concat([df, merged_df], ignore_index=True)
