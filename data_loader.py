"""
IMPROVED Data Loading and Preprocessing Module
Enhanced augmentation and class balancing for higher accuracy
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import logging

from config import Config

# Setup logging
logging.basicConfig(level=getattr(logging, Config.LOG_LEVEL))
logger = logging.getLogger(__name__)

class CattleDiseaseDataset(Dataset):
    """Enhanced Dataset for Cattle Disease Classification"""
    
    def __init__(self, dataframe, transform=None, is_training=True):
        self.dataframe = dataframe
        self.transform = transform
        self.is_training = is_training
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        
        # Load image
        image_path = row['image_path']
        try:
            image = Image.open(image_path).convert('RGB')
            
            # Check if image is valid
            if image.size[0] < 50 or image.size[1] < 50:
                logger.warning(f"Image too small: {image_path}")
                # Create a larger placeholder
                image = image.resize((224, 224))
                
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get labels
        species_label = row['species_encoded']
        disease_label = row['disease_encoded']
        combined_label = row['combined_encoded']
        
        return {
            'image': image,
            'species_label': torch.tensor(species_label, dtype=torch.long),
            'disease_label': torch.tensor(disease_label, dtype=torch.long),
            'combined_label': torch.tensor(combined_label, dtype=torch.long),
            'species': row['species'],
            'disease': row['disease'],
            'image_path': image_path
        }

class DataManager:
    """Enhanced Data Manager with class balancing"""
    
    def __init__(self):
        self.species_encoder = LabelEncoder()
        self.disease_encoder = LabelEncoder()
        self.combined_encoder = LabelEncoder()
        self.train_df = None
        self.test_df = None
        self.class_weights = None
        
    def create_dataset_metadata(self):
        """Create metadata CSV from folder structure"""
        logger.info("Creating dataset metadata...")
        
        data_records = []
        data_root = Path(Config.DATA_ROOT)
        
        if not data_root.exists():
            raise FileNotFoundError(f"Data directory {Config.DATA_ROOT} not found!")
        
        # Walk through the directory structure
        for species_dir in data_root.iterdir():
            if not species_dir.is_dir():
                continue
                
            species_name = species_dir.name
            logger.info(f"Processing species: {species_name}")
            
            for split in ['train', 'test']:
                split_dir = species_dir / split
                if not split_dir.exists():
                    logger.warning(f"Split directory {split_dir} not found, skipping...")
                    continue
                
                for disease_dir in split_dir.iterdir():
                    if not disease_dir.is_dir():
                        continue
                        
                    disease_name = disease_dir.name
                    disease_name = disease_name.replace(' ', '_').replace('-', '_')
                    
                    # Find all image files
                    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
                    image_count = 0
                    
                    for ext in image_extensions:
                        for image_path in disease_dir.glob(f"*{ext}"):
                            data_records.append({
                                'image_path': str(image_path),
                                'species': species_name,
                                'disease': disease_name,
                                'split': split,
                                'combined_label': f"{species_name}_{disease_name}"
                            })
                            image_count += 1
                        for image_path in disease_dir.glob(f"*{ext.upper()}"):
                            data_records.append({
                                'image_path': str(image_path),
                                'species': species_name,
                                'disease': disease_name,
                                'split': split,
                                'combined_label': f"{species_name}_{disease_name}"
                            })
                            image_count += 1
                    
                    logger.info(f"  {split}/{disease_name}: {image_count} images")
        
        if not data_records:
            raise ValueError("No image files found in the dataset!")
        
        # Create DataFrame
        df = pd.DataFrame(data_records)
        
        # Encode labels
        df['species_encoded'] = self.species_encoder.fit_transform(df['species'])
        df['disease_encoded'] = self.disease_encoder.fit_transform(df['disease'])
        df['combined_encoded'] = self.combined_encoder.fit_transform(df['combined_label'])
        
        # Split into train/test
        self.train_df = df[df['split'] == 'train'].reset_index(drop=True)
        self.test_df = df[df['split'] == 'test'].reset_index(drop=True)
        
        # Compute class weights for imbalanced data
        if Config.USE_CLASS_WEIGHTS and len(self.train_df) > 0:
            self.class_weights = self._compute_class_weights()
        
        # Save metadata
        df.to_csv(os.path.join(Config.RESULTS_DIR, 'dataset_metadata.csv'), index=False)
        
        # Print class distribution
        self._print_class_distribution()
        
        logger.info(f"Dataset created:")
        logger.info(f"  Total images: {len(df)}")
        logger.info(f"  Training images: {len(self.train_df)}")
        logger.info(f"  Test images: {len(self.test_df)}")
        logger.info(f"  Species: {len(self.species_encoder.classes_)}")
        logger.info(f"  Diseases: {len(self.disease_encoder.classes_)}")
        logger.info(f"  Combined classes: {len(self.combined_encoder.classes_)}")
        
        return df
    
    def _compute_class_weights(self):
        """Compute class weights for imbalanced datasets"""
        labels = self.train_df['combined_encoded'].values
        classes = np.unique(labels)
        
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=labels
        )
        
        class_weights_dict = dict(zip(classes, weights))
        logger.info(f"Computed class weights for {len(classes)} classes")
        
        return torch.FloatTensor(weights)
    
    def _print_class_distribution(self):
        """Print class distribution statistics"""
        logger.info("\nClass Distribution:")
        
        train_dist = self.train_df['combined_label'].value_counts()
        test_dist = self.test_df['combined_label'].value_counts()
        
        logger.info("Training set:")
        for label, count in train_dist.items():
            logger.info(f"  {label}: {count} samples")
        
        logger.info("Test set:")
        for label, count in test_dist.items():
            logger.info(f"  {label}: {count} samples")
    
    def get_transforms(self, is_training=True):
        """Enhanced image transforms with stronger augmentation"""
        
        if is_training:
            transform_list = [
                transforms.Resize((256, 256)),  # Resize to slightly larger
                transforms.RandomResizedCrop(Config.IMAGE_SIZE, scale=(0.8, 1.0)),
                transforms.RandomRotation(Config.AUGMENTATION['rotation_range']),
                transforms.RandomHorizontalFlip(p=0.5 if Config.AUGMENTATION['horizontal_flip'] else 0),
            ]
            
            # Add color jitter if enabled
            if Config.AUGMENTATION.get('color_jitter', False):
                transform_list.append(
                    transforms.ColorJitter(
                        brightness=Config.AUGMENTATION['brightness_range'],
                        contrast=Config.AUGMENTATION.get('contrast_range', [0.8, 1.2]),
                        saturation=Config.AUGMENTATION.get('saturation_range', [0.8, 1.2]),
                        hue=0.1
                    )
                )
            
            # Add random perspective
            transform_list.append(transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)))
            
            # Normalize
            transform_list.extend([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            transform = transforms.Compose(transform_list)
        else:
            # Test time transforms (with optional TTA)
            transform = transforms.Compose([
                transforms.Resize(Config.IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        
        return transform
    
    def get_dataloaders(self, use_weighted_sampling=True):
        """Create train and test dataloaders with optional weighted sampling"""
        
        if self.train_df is None or self.test_df is None:
            self.create_dataset_metadata()
        
        # Create datasets
        train_dataset = CattleDiseaseDataset(
            self.train_df, 
            transform=self.get_transforms(is_training=True),
            is_training=True
        )
        
        test_dataset = CattleDiseaseDataset(
            self.test_df, 
            transform=self.get_transforms(is_training=False),
            is_training=False
        )
        
        # Create weighted sampler for imbalanced classes
        if use_weighted_sampling and Config.USE_CLASS_WEIGHTS:
            labels = self.train_df['combined_encoded'].values
            class_counts = np.bincount(labels)
            weights = 1.0 / class_counts[labels]
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(weights),
                replacement=True
            )
            shuffle = False
        else:
            sampler = None
            shuffle = True
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True,
            drop_last=True  # Drop last incomplete batch
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True
        )
        
        return train_loader, test_loader
    
    def get_class_info(self):
        """Get class information for model initialization"""
        if self.train_df is None:
            self.create_dataset_metadata()
            
        return {
            'num_species': len(self.species_encoder.classes_),
            'num_diseases': len(self.disease_encoder.classes_),
            'num_combined': len(self.combined_encoder.classes_),
            'species_classes': list(self.species_encoder.classes_),
            'disease_classes': list(self.disease_encoder.classes_),
            'combined_classes': list(self.combined_encoder.classes_),
            'class_weights': self.class_weights
        }

# Example usage and testing
if __name__ == "__main__":
    Config.create_directories()
    
    # Initialize data manager
    data_manager = DataManager()
    
    # Create dataset
    try:
        df = data_manager.create_dataset_metadata()
        print("Dataset metadata created successfully!")
        
        # Get dataloaders
        train_loader, test_loader = data_manager.get_dataloaders()
        print(f"Dataloaders created - Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
        
        # Test loading a batch
        batch = next(iter(train_loader))
        print(f"Batch shape: {batch['image'].shape}")
        print(f"Species labels: {batch['species_label']}")
        print(f"Disease labels: {batch['disease_label']}")
        
        # Print class info
        class_info = data_manager.get_class_info()
        print(f"\nClass info:")
        print(f"  Combined classes: {class_info['num_combined']}")
        if class_info['class_weights'] is not None:
            print(f"  Class weights shape: {class_info['class_weights'].shape}")
        
    except Exception as e:
        logger.error(f"Error in data loading: {e}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()