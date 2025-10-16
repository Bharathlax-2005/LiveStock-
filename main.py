"""
Main Training and Evaluation Script
Complete pipeline for hybrid quantum-classical cattle disease classification
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import json
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from config import Config
from data_loader import DataManager
from feature_extractor import FeatureExtractionPipeline
from quantum_circuit import HybridQuantumClassifier, QuantumCircuitAnalyzer
from trainer import ModelTrainer
from classical_baseline import create_classical_baseline, ClassicalTrainer

# Setup logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class QuantumDataLoader:
    """Custom data loader that includes quantum features"""
    
    def __init__(self, original_loader, quantum_features, labels):
        self.original_loader = original_loader
        self.quantum_features = torch.tensor(quantum_features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __iter__(self):
        feature_idx = 0
        for batch in self.original_loader:
            batch_size = len(batch['image'])
            
            # Add quantum features to batch
            batch['quantum_features'] = self.quantum_features[feature_idx:feature_idx + batch_size]
            
            feature_idx += batch_size
            yield batch
            
    def __len__(self):
        return len(self.original_loader)

def prepare_quantum_dataloaders(train_loader, test_loader, feature_pipeline):
    """Prepare dataloaders with quantum features"""
    
    logger.info("Preparing quantum feature dataloaders...")
    
    # Extract and transform features
    train_features, train_labels = feature_pipeline.fit_preprocessor(train_loader)
    test_features, test_labels = feature_pipeline.transform_features(test_loader)
    
    # Create quantum dataloaders
    quantum_train_loader = QuantumDataLoader(train_loader, train_features, train_labels)
    quantum_test_loader = QuantumDataLoader(test_loader, test_features, test_labels)
    
    logger.info(f"Quantum features prepared:")
    logger.info(f"  Train features: {train_features.shape}")
    logger.info(f"  Test features: {test_features.shape}")
    
    return quantum_train_loader, quantum_test_loader

def train_quantum_model(quantum_train_loader, quantum_test_loader, class_info, device):
    """Train hybrid quantum-classical model"""
    
    logger.info("="*60)
    logger.info("TRAINING HYBRID QUANTUM-CLASSICAL MODEL")
    logger.info("="*60)
    
    # Create quantum model
    quantum_model = HybridQuantumClassifier(
        num_features=Config.REDUCED_DIM,
        num_qubits=Config.NUM_QUBITS,
        num_layers=Config.NUM_LAYERS,
        num_classes=class_info['num_combined'],
        quantum_backend=Config.QUANTUM_BACKEND
    )
    
    # Analyze quantum circuit
    QuantumCircuitAnalyzer.print_circuit_info(quantum_model)
    
    # Create trainer
    trainer = ModelTrainer(quantum_model, device=device, class_info=class_info)
    trainer.setup_training(
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
        patience=Config.PATIENCE
    )
    
    # Train model
    history = trainer.train(
        train_loader=quantum_train_loader,
        val_loader=quantum_test_loader,  # Using test as validation due to small dataset
        epochs=Config.EPOCHS,
        save_dir=Config.MODEL_DIR
    )
    
    # Evaluate model
    results = trainer.evaluate(quantum_test_loader, class_info['combined_classes'])
    
    # Plot results
    trainer.plot_training_curves(
        save_path=os.path.join(Config.RESULTS_DIR, 'quantum_training_curves.png')
    )
    trainer.plot_confusion_matrix(
        results, 
        class_names=class_info['combined_classes'],
        save_path=os.path.join(Config.RESULTS_DIR, 'quantum_confusion_matrix.png')
    )
    
    # Save results
    trainer.save_results(results, os.path.join(Config.RESULTS_DIR, 'quantum_results.json'))
    
    return quantum_model, trainer, results

def train_classical_baselines(quantum_train_loader, quantum_test_loader, train_loader, test_loader, class_info, device):
    """Train classical baseline models"""
    
    logger.info("="*60)
    logger.info("TRAINING CLASSICAL BASELINE MODELS")
    logger.info("="*60)
    
    results = {}
    
    # 1. MLP baseline (using quantum features)
    logger.info("Training MLP baseline with quantum features...")
    mlp_model = create_classical_baseline(
        input_dim=Config.REDUCED_DIM,
        num_classes=class_info['num_combined'],
        model_type='mlp'
    )
    
    mlp_trainer = ClassicalTrainer(mlp_model, device=device)
    mlp_trainer.setup_training(
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    mlp_history = mlp_trainer.train(
        train_loader=quantum_train_loader,
        val_loader=quantum_test_loader,
        epochs=Config.EPOCHS,
        use_quantum_features=True
    )
    
    mlp_results = mlp_trainer.evaluate(quantum_test_loader, use_quantum_features=True)
    results['mlp'] = mlp_results
    
    # 2. CNN baseline (using raw images)
    logger.info("Training CNN baseline with raw images...")
    cnn_model = create_classical_baseline(
        input_dim=None,
        num_classes=class_info['num_combined'],
        model_type='cnn'
    )
    
    cnn_trainer = ClassicalTrainer(cnn_model, device=device)
    cnn_trainer.setup_training(
        learning_rate=Config.LEARNING_RATE * 0.1,  # Lower LR for CNN
        weight_decay=Config.WEIGHT_DECAY
    )
    
    cnn_history = cnn_trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        epochs=Config.EPOCHS,
        use_quantum_features=False
    )
    
    cnn_results = cnn_trainer.evaluate(test_loader, use_quantum_features=False)
    results['cnn'] = cnn_results
    
    # Save classical results
    with open(os.path.join(Config.RESULTS_DIR, 'classical_results.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, model_results in results.items():
            serializable_results[model_name] = {}
            for key, value in model_results.items():
                if isinstance(value, np.ndarray):
                    serializable_results[model_name][key] = value.tolist()
                else:
                    serializable_results[model_name][key] = value
        
        json.dump(serializable_results, f, indent=2)
    
    return results

def compare_models(quantum_results, classical_results):
    """Compare quantum and classical model performance"""
    
    logger.info("="*60)
    logger.info("MODEL COMPARISON")
    logger.info("="*60)
    
    # Prepare comparison data
    models = ['Quantum Hybrid', 'Classical MLP', 'Classical CNN']
    accuracies = [
        quantum_results['accuracy'],
        classical_results['mlp']['accuracy'],
        classical_results['cnn']['accuracy']
    ]
    f1_scores = [
        quantum_results['f1_score'],
        classical_results['mlp']['f1_score'],
        classical_results['cnn']['f1_score']
    ]
    
    # Print comparison table
    print(f"\n{'Model':<20} {'Accuracy':<12} {'F1-Score':<12} {'Improvement':<15}")
    print("-" * 65)
    
    baseline_acc = max(classical_results['mlp']['accuracy'], classical_results['cnn']['accuracy'])
    
    for i, model in enumerate(models):
        improvement = ((accuracies[i] - baseline_acc) / baseline_acc * 100) if i == 0 else 0
        improvement_str = f"+{improvement:.2f}%" if improvement > 0 else f"{improvement:.2f}%" if improvement < 0 else "baseline"
        
        print(f"{model:<20} {accuracies[i]:<12.4f} {f1_scores[i]:<12.4f} {improvement_str:<15}")
    
    # Create comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Accuracy comparison
    bars1 = ax1.bar(models, accuracies, color=['red', 'blue', 'green'], alpha=0.7)
    ax1.set_title('Model Accuracy Comparison')
    ax1.set_ylabel('Accuracy')
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    # F1-Score comparison
    bars2 = ax2.bar(models, f1_scores, color=['red', 'blue', 'green'], alpha=0.7)
    ax2.set_title('Model F1-Score Comparison')
    ax2.set_ylabel('F1-Score')
    ax2.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, f1 in zip(bars2, f1_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Statistical significance test (if needed)
    logger.info(f"\nQuantum model shows {improvement:.2f}% {'improvement' if improvement > 0 else 'degradation'} over best classical baseline")

def create_inference_demo(quantum_model, feature_pipeline, class_info):
    """Create a simple inference demonstration"""
    
    logger.info("Creating inference demonstration...")
    
    inference_code = f'''
"""
Inference Demo for Hybrid Quantum-Classical Cattle Disease Classification
"""

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# Load trained models (you need to load your saved models)
# quantum_model = HybridQuantumClassifier(...)
# feature_pipeline = FeatureExtractionPipeline(...)

class CattleDiseasePredictor:
    def __init__(self, quantum_model, feature_pipeline, class_names):
        self.quantum_model = quantum_model
        self.feature_pipeline = feature_pipeline
        self.class_names = class_names
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path):
        """Predict disease from image"""
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)
        
        # Extract CNN features
        with torch.no_grad():
            cnn_features = self.feature_pipeline.cnn_extractor(image_tensor)
        
        # Apply quantum preprocessing
        quantum_features = self.feature_pipeline.preprocessor.transform(cnn_features)
        quantum_features = torch.tensor(quantum_features, dtype=torch.float32)
        
        # Quantum prediction
        with torch.no_grad():
            self.quantum_model.eval()
            outputs = self.quantum_model(quantum_features)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            predicted_class = np.argmax(probabilities)
        
        # Parse results
        predicted_label = self.class_names[predicted_class]
        species, disease = predicted_label.split('_', 1)
        confidence = probabilities[predicted_class]
        
        return {{
            'species': species,
            'disease': disease,
            'confidence': confidence,
            'probabilities': probabilities,
            'predicted_class': predicted_class
        }}

# Example usage:
# predictor = CattleDiseasePredictor(quantum_model, feature_pipeline, class_names)
# result = predictor.predict('path/to/cattle/image.jpg')
# print(f"Species: {{result['species']}}, Disease: {{result['disease']}}, Confidence: {{result['confidence']:.2f}}")

# Class names from your dataset:
CLASS_NAMES = {class_info['combined_classes']}
'''
    
    with open(os.path.join(Config.RESULTS_DIR, 'inference_demo.py'), 'w') as f:
        f.write(inference_code)
    
    logger.info(f"Inference demo saved to {Config.RESULTS_DIR}/inference_demo.py")

def main():
    """Main execution function"""
    
    parser = argparse.ArgumentParser(description='Hybrid Quantum-Classical Cattle Disease Classification')
    parser.add_argument('--data_path', type=str, default=Config.DATA_ROOT, 
                       help='Path to cattle dataset')
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                       help='Batch size for training')
    parser.add_argument('--quantum_only', action='store_true',
                       help='Train only quantum model (skip classical baselines)')
    parser.add_argument('--classical_only', action='store_true',
                       help='Train only classical models (skip quantum)')
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    Config.DATA_ROOT = args.data_path
    Config.EPOCHS = args.epochs
    Config.BATCH_SIZE = args.batch_size
    
    # Create directories
    Config.create_directories()
    
    logger.info("="*80)
    logger.info("HYBRID QUANTUM-CLASSICAL CATTLE DISEASE CLASSIFICATION")
    logger.info("="*80)
    logger.info(f"Configuration:")
    logger.info(f"  Data path: {Config.DATA_ROOT}")
    logger.info(f"  Epochs: {Config.EPOCHS}")
    logger.info(f"  Batch size: {Config.BATCH_SIZE}")
    logger.info(f"  Quantum backend: {Config.QUANTUM_BACKEND}")
    logger.info(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    try:
        # 1. Data Loading
        logger.info("\\nStep 1: Loading and preprocessing data...")
        data_manager = DataManager()
        train_loader, test_loader = data_manager.get_dataloaders()
        class_info = data_manager.get_class_info()
        
        logger.info(f"Dataset loaded successfully:")
        logger.info(f"  Train samples: {len(train_loader.dataset)}")
        logger.info(f"  Test samples: {len(test_loader.dataset)}")
        logger.info(f"  Classes: {class_info['num_combined']}")
        
        # 2. Feature Extraction
        logger.info("\\nStep 2: Setting up feature extraction pipeline...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        feature_pipeline = FeatureExtractionPipeline(device=device)
        
        # Prepare quantum dataloaders
        quantum_train_loader, quantum_test_loader = prepare_quantum_dataloaders(
            train_loader, test_loader, feature_pipeline
        )
        
        # Save feature pipeline
        feature_pipeline.save(Config.MODEL_DIR)
        
        results = {}
        
        # 3. Train Quantum Model
        if not args.classical_only:
            quantum_model, quantum_trainer, quantum_results = train_quantum_model(
                quantum_train_loader, quantum_test_loader, class_info, device
            )
            results['quantum'] = quantum_results
        
        # 4. Train Classical Baselines
        if not args.quantum_only:
            classical_results = train_classical_baselines(
                quantum_train_loader, quantum_test_loader, 
                train_loader, test_loader, class_info, device
            )
            results['classical'] = classical_results
        
        # 5. Model Comparison
        if not args.classical_only and not args.quantum_only:
            compare_models(results['quantum'], results['classical'])
        
        # 6. Create Inference Demo
        if not args.classical_only:
            create_inference_demo(quantum_model, feature_pipeline, class_info)
        
        logger.info("\\n" + "="*80)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*80)
        logger.info(f"Results saved to: {Config.RESULTS_DIR}")
        logger.info(f"Models saved to: {Config.MODEL_DIR}")
        
        if not args.classical_only:
            logger.info(f"\\nQuantum Model Performance:")
            logger.info(f"  Accuracy: {results['quantum']['accuracy']:.4f}")
            logger.info(f"  F1-Score: {results['quantum']['f1_score']:.4f}")
        
        if not args.quantum_only:
            logger.info(f"\\nBest Classical Model Performance:")
            best_classical = max(results['classical'].items(), key=lambda x: x[1]['accuracy'])
            logger.info(f"  Model: {best_classical[0].upper()}")
            logger.info(f"  Accuracy: {best_classical[1]['accuracy']:.4f}")
            logger.info(f"  F1-Score: {best_classical[1]['f1_score']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        logger.error("Please check your dataset structure and requirements")
        raise

if __name__ == "__main__":
    main()