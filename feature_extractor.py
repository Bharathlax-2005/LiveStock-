"""
Feature Extraction Module
Classical CNN feature extraction and dimensionality reduction using PCA
"""

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from pathlib import Path

from config import Config

logger = logging.getLogger(__name__)

class CNNFeatureExtractor(nn.Module):
    """CNN-based feature extractor using pretrained models"""
    
    def __init__(self, model_name='resnet18', feature_dim=512, freeze=True):
        super(CNNFeatureExtractor, self).__init__()
        
        self.model_name = model_name
        self.feature_dim = feature_dim
        
        # Load pretrained model
        if model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=True)
            # Remove the final classification layer
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
            
        elif model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=True)
            # Remove classifier
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Freeze backbone if required
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Add adaptive pooling to ensure consistent output size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        
        logger.info(f"Initialized {model_name} feature extractor (frozen: {freeze})")
        
    def forward(self, x):
        """Extract features from input images"""
        features = self.backbone(x)
        
        # Ensure consistent shape
        if len(features.shape) == 4:  # If spatial dimensions remain
            features = self.adaptive_pool(features)
        
        features = self.flatten(features)
        return features
    
    def get_feature_dim(self):
        """Get the output feature dimension"""
        # Test with dummy input
        dummy_input = torch.randn(1, 3, *Config.IMAGE_SIZE)
        with torch.no_grad():
            features = self.forward(dummy_input)
        return features.shape[1]

class QuantumFeaturePreprocessor:
    """Preprocesses CNN features for quantum encoding"""
    
    def __init__(self, target_dim=8, normalize=True):
        self.target_dim = target_dim
        self.normalize = normalize
        self.pca = None
        self.scaler = None
        self.is_fitted = False
        
    def fit(self, features):
        """Fit PCA and scaler on training features"""
        logger.info(f"Fitting feature preprocessor on {features.shape[0]} samples...")
        
        # Convert to numpy if tensor
        if torch.is_tensor(features):
            features = features.detach().cpu().numpy()
        
        # Normalize features first
        if self.normalize:
            self.scaler = StandardScaler()
            features_scaled = self.scaler.fit_transform(features)
        else:
            features_scaled = features
        
        # Apply PCA
        self.pca = PCA(n_components=self.target_dim, random_state=42)
        reduced_features = self.pca.fit_transform(features_scaled)
        
        self.is_fitted = True
        
        # Log explained variance
        explained_var = self.pca.explained_variance_ratio_
        total_var = np.sum(explained_var)
        logger.info(f"PCA fitted: {self.target_dim} components explain {total_var:.3f} of variance")
        logger.info(f"Individual explained variance: {explained_var}")
        
        return reduced_features
    
    def transform(self, features):
        """Transform features using fitted PCA and scaler"""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted! Call fit() first.")
        
        # Convert to numpy if tensor
        if torch.is_tensor(features):
            features = features.detach().cpu().numpy()
        
        # Apply normalization
        if self.normalize and self.scaler is not None:
            features_scaled = self.scaler.transform(features)
        else:
            features_scaled = features
        
        # Apply PCA
        reduced_features = self.pca.transform(features_scaled)
        
        return reduced_features
    
    def fit_transform(self, features):
        """Fit and transform in one step"""
        return self.fit(features)
    
    def save(self, filepath):
        """Save the fitted preprocessor"""
        if not self.is_fitted:
            logger.warning("Trying to save unfitted preprocessor!")
            return
        
        preprocessor_data = {
            'pca': self.pca,
            'scaler': self.scaler,
            'target_dim': self.target_dim,
            'normalize': self.normalize,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(preprocessor_data, filepath)
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load(self, filepath):
        """Load a fitted preprocessor"""
        preprocessor_data = joblib.load(filepath)
        
        self.pca = preprocessor_data['pca']
        self.scaler = preprocessor_data['scaler']
        self.target_dim = preprocessor_data['target_dim']
        self.normalize = preprocessor_data['normalize']
        self.is_fitted = preprocessor_data['is_fitted']
        
        logger.info(f"Preprocessor loaded from {filepath}")

class FeatureExtractionPipeline:
    """Complete feature extraction pipeline"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.cnn_extractor = CNNFeatureExtractor(
            model_name=Config.CNN_MODEL,
            freeze=True
        ).to(device)
        
        self.preprocessor = QuantumFeaturePreprocessor(
            target_dim=Config.REDUCED_DIM,
            normalize=True
        )
        
        self.is_fitted = False
        
    def extract_cnn_features(self, dataloader, max_samples=None):
        """Extract CNN features from a dataloader"""
        logger.info("Extracting CNN features...")
        
        self.cnn_extractor.eval()
        all_features = []
        all_labels = []
        sample_count = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                images = batch['image'].to(self.device)
                labels = batch['combined_label']
                
                # Extract features
                features = self.cnn_extractor(images)
                
                all_features.append(features.cpu())
                all_labels.append(labels)
                
                sample_count += len(images)
                
                if max_samples and sample_count >= max_samples:
                    break
                
                if batch_idx % 10 == 0:
                    logger.info(f"Processed {batch_idx + 1} batches, {sample_count} samples")
        
        # Concatenate all features
        all_features = torch.cat(all_features, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        logger.info(f"Extracted features shape: {all_features.shape}")
        return all_features, all_labels
    
    def fit_preprocessor(self, train_loader):
        """Fit the quantum feature preprocessor on training data"""
        # Extract CNN features from training data
        train_features, train_labels = self.extract_cnn_features(train_loader)
        
        # Fit PCA preprocessor
        reduced_features = self.preprocessor.fit_transform(train_features)
        
        self.is_fitted = True
        
        return reduced_features, train_labels
    
    def transform_features(self, dataloader):
        """Transform features using fitted pipeline"""
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted! Call fit_preprocessor() first.")
        
        # Extract CNN features
        features, labels = self.extract_cnn_features(dataloader)
        
        # Apply quantum preprocessing
        reduced_features = self.preprocessor.transform(features)
        
        return reduced_features, labels
    
    def save(self, model_dir):
        """Save the complete pipeline"""
        model_dir = Path(model_dir)
        model_dir.mkdir(exist_ok=True)
        
        # Save CNN extractor
        torch.save(self.cnn_extractor.state_dict(), model_dir / 'cnn_extractor.pth')
        
        # Save preprocessor
        self.preprocessor.save(model_dir / 'preprocessor.pkl')
        
        logger.info(f"Feature extraction pipeline saved to {model_dir}")
    
    def load(self, model_dir):
        """Load a saved pipeline"""
        model_dir = Path(model_dir)
        
        # Load CNN extractor
        cnn_path = model_dir / 'cnn_extractor.pth'
        if cnn_path.exists():
            self.cnn_extractor.load_state_dict(torch.load(cnn_path, map_location=self.device))
            logger.info("CNN extractor loaded")
        
        # Load preprocessor
        preprocessor_path = model_dir / 'preprocessor.pkl'
        if preprocessor_path.exists():
            self.preprocessor.load(preprocessor_path)
            self.is_fitted = True
            logger.info("Preprocessor loaded")
        
        logger.info(f"Feature extraction pipeline loaded from {model_dir}")

# Example usage and testing
if __name__ == "__main__":
    from data_loader import DataManager
    
    Config.create_directories()
    
    # Initialize data manager
    data_manager = DataManager()
    train_loader, test_loader = data_manager.get_dataloaders()
    
    # Initialize feature extraction pipeline
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feature_pipeline = FeatureExtractionPipeline(device=device)
    
    # Test feature extraction
    try:
        logger.info("Testing feature extraction pipeline...")
        
        # Fit on training data
        train_features, train_labels = feature_pipeline.fit_preprocessor(train_loader)
        print(f"Training features shape after preprocessing: {train_features.shape}")
        
        # Transform test data
        test_features, test_labels = feature_pipeline.transform_features(test_loader)
        print(f"Test features shape after preprocessing: {test_features.shape}")
        
        # Save pipeline
        feature_pipeline.save(Config.MODEL_DIR)
        print("Feature extraction pipeline saved successfully!")
        
    except Exception as e:
        logger.error(f"Error in feature extraction: {e}")
        print(f"Error: {e}")