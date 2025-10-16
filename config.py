"""
IMPROVED Configuration for Higher Accuracy
Optimized hyperparameters for cattle disease classification
"""

import os
from pathlib import Path

class Config:
    # Data Configuration
    DATA_ROOT = "./cattle"
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 16  # Increased for better gradient estimation
    NUM_WORKERS = 2
    
    # Feature Extraction
    CNN_MODEL = "resnet18"  # Proven architecture
    FEATURE_DIM = 512
    REDUCED_DIM = 16  # INCREASED from 8 - more features for better representation
    
    # Quantum Configuration
    NUM_QUBITS = 4
    NUM_LAYERS = 3  # INCREASED from 2 - deeper circuit for more expressivity
    QUANTUM_BACKEND = "aer_simulator"
    SHOTS = 2048  # INCREASED from 1024 - more shots for better measurements
    
    # Training Configuration - OPTIMIZED
    EPOCHS = 100  # INCREASED - more training time
    LEARNING_RATE = 0.0005  # REDUCED - more stable training
    WEIGHT_DECAY = 1e-5  # Reduced weight decay
    PATIENCE = 15  # Increased patience for early stopping
    
    # Learning Rate Scheduling
    USE_LR_SCHEDULER = True
    LR_SCHEDULER_FACTOR = 0.5
    LR_SCHEDULER_PATIENCE = 7
    MIN_LR = 1e-7
    
    # Data Augmentation - ENHANCED
    AUGMENTATION = {
        'rotation_range': 30,  # Increased rotation
        'brightness_range': [0.7, 1.3],  # Wider brightness range
        'contrast_range': [0.8, 1.2],
        'saturation_range': [0.8, 1.2],
        'horizontal_flip': True,
        'vertical_flip': False,
        'random_crop': True,
        'color_jitter': True
    }
    
    # Model Saving
    MODEL_DIR = "./models"
    RESULTS_DIR = "./results"
    
    # IBM Quantum (Optional)
    IBM_QUANTUM_TOKEN = None
    IBM_QUANTUM_BACKEND = "ibm_brisbane"
    
    # Logging
    LOG_LEVEL = "INFO"
    WANDB_PROJECT = "quantum-cattle-classification"
    
    # Advanced Training Options
    USE_MIXUP = False  # Mixup augmentation for small datasets
    MIXUP_ALPHA = 0.2
    
    USE_LABEL_SMOOTHING = True  # Prevents overconfident predictions
    LABEL_SMOOTHING = 0.1
    
    USE_GRADIENT_CLIPPING = True
    GRADIENT_CLIP_VALUE = 1.0
    
    # Class Balancing
    USE_CLASS_WEIGHTS = True  # Important for imbalanced datasets
    
    # Ensemble Options
    USE_TEST_TIME_AUGMENTATION = True  # TTA for better test accuracy
    TTA_ITERATIONS = 5
    
    @staticmethod
    def create_directories():
        """Create necessary directories"""
        os.makedirs(Config.MODEL_DIR, exist_ok=True)
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)
        
    @staticmethod
    def get_optimizer_params():
        """Get optimizer parameters"""
        return {
            'lr': Config.LEARNING_RATE,
            'weight_decay': Config.WEIGHT_DECAY,
            'betas': (0.9, 0.999),  # Adam parameters
            'eps': 1e-8
        }
    
    @staticmethod
    def get_scheduler_params():
        """Get learning rate scheduler parameters"""
        return {
            'factor': Config.LR_SCHEDULER_FACTOR,
            'patience': Config.LR_SCHEDULER_PATIENCE,
            'min_lr': Config.MIN_LR,
            'verbose': True
        }