"""
Classical Baseline Model
Pure classical neural network for comparison with quantum hybrid model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from config import Config

logger = logging.getLogger(__name__)

class ClassicalMLP(nn.Module):
    """Multi-Layer Perceptron for classical baseline"""
    
    def __init__(self, input_dim, num_classes, hidden_dims=[128, 64, 32]):
        super(ClassicalMLP, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Classical MLP initialized:")
        logger.info(f"  Input dim: {input_dim}")
        logger.info(f"  Hidden dims: {hidden_dims}")
        logger.info(f"  Output dim: {num_classes}")
        logger.info(f"  Total parameters: {self.count_parameters()}")
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)
    
    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class ClassicalCNN(nn.Module):
    """Convolutional Neural Network baseline working directly on images"""
    
    def __init__(self, num_classes, input_channels=3):
        super(ClassicalCNN, self).__init__()
        
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # First block
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            
            # Second block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            
            # Third block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            
            # Fourth block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Dropout2d(0.25)
        )
        
        # Calculate the size of flattened features
        self.feature_size = 256 * 4 * 4  # 4096
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(256, num_classes)
        )
        
        self._initialize_weights()
        
        logger.info(f"Classical CNN initialized:")
        logger.info(f"  Input channels: {input_channels}")
        logger.info(f"  Output classes: {num_classes}")
        logger.info(f"  Feature size: {self.feature_size}")
        logger.info(f"  Total parameters: {self.count_parameters()}")
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Convolutional feature extraction
        features = self.conv_layers(x)
        
        # Flatten
        features = features.view(features.size(0), -1)
        
        # Classification
        output = self.classifier(features)
        
        return output
    
    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class ClassicalTrainer:
    """Trainer for classical baseline models"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_state = None
    
    def setup_training(self, learning_rate=0.001, weight_decay=1e-4):
        """Setup training components"""
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )
        
        logger.info("Classical training setup completed")
    
    def train_epoch(self, train_loader, use_quantum_features=True):
        """Train for one epoch"""
        
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        progress_bar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Select input based on model type
            if use_quantum_features:
                # For MLP using preprocessed features
                inputs = batch['quantum_features'].to(self.device).float()
            else:
                # For CNN using raw images
                inputs = batch['image'].to(self.device).float()
            
            labels = batch['combined_label'].to(self.device).long()
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            try:
                # Forward pass
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Update weights
                self.optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.0 * correct_predictions / total_samples:.2f}%'
                })
                
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct_predictions / total_samples
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, val_loader, use_quantum_features=True):
        """Validate for one epoch"""
        
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", leave=False):
                # Select input based on model type
                if use_quantum_features:
                    inputs = batch['quantum_features'].to(self.device).float()
                else:
                    inputs = batch['image'].to(self.device).float()
                
                labels = batch['combined_label'].to(self.device).long()
                
                try:
                    # Forward pass
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    
                    # Statistics
                    running_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total_samples += labels.size(0)
                    correct_predictions += (predicted == labels).sum().item()
                    
                    # Store for detailed metrics
                    all_predictions.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    
                except Exception as e:
                    logger.error(f"Error in validation batch: {e}")
                    continue
        
        epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
        epoch_acc = 100.0 * correct_predictions / total_samples if total_samples > 0 else 0.0
        
        return epoch_loss, epoch_acc, all_predictions, all_labels
    
    def train(self, train_loader, val_loader, epochs=50, use_quantum_features=True):
        """Complete training loop"""
        
        logger.info(f"Starting classical training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Training
            train_loss, train_acc = self.train_epoch(train_loader, use_quantum_features)
            
            # Validation
            val_loss, val_acc, _, _ = self.validate_epoch(val_loader, use_quantum_features)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
            
            # Logging
            if (epoch + 1) % 5 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}:")
                logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
                logger.info(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
        
        logger.info(f"Classical training completed. Best validation accuracy: {self.best_val_acc:.2f}%")
        
        return self.history
    
    def evaluate(self, test_loader, use_quantum_features=True):
        """Evaluate the model"""
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                if use_quantum_features:
                    inputs = batch['quantum_features'].to(self.device).float()
                else:
                    inputs = batch['image'].to(self.device).float()
                
                labels = batch['combined_label'].cpu().numpy()
                
                try:
                    outputs = self.model(inputs)
                    _, predicted = torch.max(outputs, 1)
                    predictions = predicted.cpu().numpy()
                    
                    all_predictions.extend(predictions)
                    all_labels.extend(labels)
                    
                except Exception as e:
                    logger.error(f"Error in evaluation batch: {e}")
                    continue
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': all_predictions,
            'true_labels': all_labels
        }
        
        logger.info(f"Classical Model Evaluation:")
        logger.info(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        
        return results

def create_classical_baseline(input_dim, num_classes, model_type='mlp'):
    """Factory function to create classical baseline models"""
    
    if model_type == 'mlp':
        return ClassicalMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=[128, 64, 32]
        )
    elif model_type == 'cnn':
        return ClassicalCNN(
            num_classes=num_classes,
            input_channels=3
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# Example usage
if __name__ == "__main__":
    
    print("Classical baseline models loaded successfully!")
    
    # Example model creation
    mlp_model = create_classical_baseline(
        input_dim=Config.REDUCED_DIM,
        num_classes=10,  # Example
        model_type='mlp'
    )
    
    cnn_model = create_classical_baseline(
        input_dim=None,  # Not needed for CNN
        num_classes=10,
        model_type='cnn'
    )
    
    print(f"MLP parameters: {mlp_model.count_parameters()}")
    print(f"CNN parameters: {cnn_model.count_parameters()}")