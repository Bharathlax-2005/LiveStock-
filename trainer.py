"""
Training Module
Handles training of hybrid quantum-classical models with proper monitoring and evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import logging
import time
import os
from pathlib import Path
import json
from tqdm import tqdm

from config import Config
from quantum_circuit import HybridQuantumClassifier

logger = logging.getLogger(__name__)

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class ModelTrainer:
    """Comprehensive training class for hybrid quantum-classical models"""
    
    def __init__(self, model, device='cpu', class_info=None):
        self.model = model.to(device)
        self.device = device
        self.class_info = class_info
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.early_stopping = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_model_state = None
        self.best_val_acc = 0.0
        
    def setup_training(self, learning_rate=0.001, weight_decay=1e-4, patience=10):
        """Setup training components"""
        
        # Optimizer - Adam is generally good for quantum circuits
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=patience//2,
            verbose=True,
            min_lr=1e-6
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=patience,
            min_delta=0.001,
            restore_best_weights=True
        )
        
        logger.info("Training setup completed")
        logger.info(f"Optimizer: Adam (lr={learning_rate}, wd={weight_decay})") 
        logger.info(f"Scheduler: ReduceLROnPlateau")
        logger.info(f"Early stopping patience: {patience}")
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        progress_bar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            features = batch['quantum_features'].to(self.device).float()
            labels = batch['combined_label'].to(self.device).long()
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            try:
                # Forward pass
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients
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
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation", leave=False):
                # Move batch to device
                features = batch['quantum_features'].to(self.device).float()
                labels = batch['combined_label'].to(self.device).long()
                
                try:
                    # Forward pass
                    outputs = self.model(features)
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
    
    def train(self, train_loader, val_loader, epochs=50, save_dir=None):
        """Complete training loop"""
        
        logger.info(f"Starting training for {epochs} epochs...")
        start_time = time.time()
        
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(exist_ok=True)
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validation
            val_loss, val_acc, val_predictions, val_labels = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                
                if save_dir:
                    torch.save(self.best_model_state, save_dir / 'best_model.pth')
            
            # Logging
            epoch_time = time.time() - epoch_start_time
            logger.info(f"Epoch {epoch+1}/{epochs} ({epoch_time:.2f}s):")
            logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            logger.info(f"  Learning Rate: {current_lr:.6f}")
            
            # Early stopping
            if self.early_stopping(val_loss, self.model):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
            
            # Save checkpoint every 10 epochs
            if save_dir and (epoch + 1) % 10 == 0:
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'history': self.history,
                    'best_val_acc': self.best_val_acc
                }
                torch.save(checkpoint, save_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        # Final statistics
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")
        logger.info(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        
        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
        
        return self.history
    
    def evaluate(self, test_loader, class_names=None):
        """Comprehensive model evaluation"""
        
        logger.info("Starting comprehensive evaluation...")
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                features = batch['quantum_features'].to(self.device).float()
                labels = batch['combined_label'].cpu().numpy()
                
                try:
                    outputs = self.model(features)
                    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
                    _, predicted = torch.max(outputs, 1)
                    predictions = predicted.cpu().numpy()
                    
                    all_predictions.extend(predictions)
                    all_labels.extend(labels)
                    all_probabilities.extend(probabilities)
                    
                except Exception as e:
                    logger.error(f"Error in evaluation batch: {e}")
                    continue
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Results dictionary
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'predictions': all_predictions,
            'true_labels': all_labels,
            'probabilities': all_probabilities
        }
        
        # Print results
        print(f"\n{'='*50}")
        print("MODEL EVALUATION RESULTS")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"{'='*50}")
        
        return results
    
    def plot_training_curves(self, save_path=None):
        """Plot training curves"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Training Loss', color='blue')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss', color='red')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy curves
        axes[0, 1].plot(self.history['train_acc'], label='Training Accuracy', color='blue')
        axes[0, 1].plot(self.history['val_acc'], label='Validation Accuracy', color='red')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate
        axes[1, 0].plot(self.history['learning_rates'], color='green')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True)
        
        # Loss difference
        if len(self.history['train_loss']) > 0 and len(self.history['val_loss']) > 0:
            loss_diff = np.array(self.history['val_loss']) - np.array(self.history['train_loss'])
            axes[1, 1].plot(loss_diff, color='purple')
            axes[1, 1].set_title('Overfitting Monitor (Val Loss - Train Loss)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss Difference')
            axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training curves saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, results, class_names=None, save_path=None):
        """Plot confusion matrix"""
        
        cm = results['confusion_matrix']
        
        plt.figure(figsize=(10, 8))
        
        if class_names and len(class_names) == cm.shape[0]:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names)
        else:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def save_results(self, results, filepath):
        """Save evaluation results"""
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            else:
                serializable_results[key] = value
        
        # Add training history
        serializable_results['training_history'] = self.history
        serializable_results['best_val_acc'] = self.best_val_acc
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")

# Example usage
if __name__ == "__main__":
    from data_loader import DataManager
    from feature_extractor import FeatureExtractionPipeline
    
    Config.create_directories()
    
    # This is a placeholder example - in real usage, you would load preprocessed data
    print("Trainer module loaded successfully!")
    print("To use the trainer:")
    print("1. Initialize your quantum classifier")
    print("2. Create trainer instance")
    print("3. Setup training components")
    print("4. Run training loop")
    print("5. Evaluate results")