"""
Quantum Circuit Module - FIXED VERSION
Compatible with latest Qiskit versions
Implements variational quantum circuits for feature encoding and classification
"""

import numpy as np
import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit.primitives import Estimator
from qiskit.quantum_info import SparsePauliOp

# Try new import structure for Qiskit ML
try:
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    QISKIT_ML_AVAILABLE = True
except ImportError:
    print("Warning: Using alternative quantum implementation")
    QISKIT_ML_AVAILABLE = False

import logging
from typing import List, Optional

from config import Config

logger = logging.getLogger(__name__)

class QuantumFeatureMap:
    """Creates quantum feature encoding circuits"""
    
    def __init__(self, num_features: int, num_qubits: int, reps: int = 2):
        self.num_features = num_features
        self.num_qubits = num_qubits
        self.reps = reps
        
    def create_angle_encoding(self) -> QuantumCircuit:
        """Create angle encoding feature map using RY and RZ rotations"""
        qc = QuantumCircuit(self.num_qubits)
        
        # Create parameter vector for features
        params = ParameterVector('x', self.num_features)
        
        param_idx = 0
        for rep in range(self.reps):
            for qubit in range(self.num_qubits):
                # Each qubit can encode 2 features (RY and RZ)
                if param_idx < self.num_features:
                    # RY rotation for first feature
                    qc.ry(params[param_idx], qubit)
                    param_idx += 1
                
                if param_idx < self.num_features:
                    # RZ rotation for second feature
                    qc.rz(params[param_idx], qubit)
                    param_idx += 1
            
            # Add entanglement between reps
            if rep < self.reps - 1:
                for qubit in range(self.num_qubits - 1):
                    qc.cx(qubit, qubit + 1)
        
        return qc, list(params)

class VariationalQuantumCircuit:
    """Variational Quantum Circuit (VQC) for classification"""
    
    def __init__(self, num_qubits: int, num_layers: int = 2):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        
    def create_ansatz(self) -> QuantumCircuit:
        """Create variational ansatz circuit"""
        qc = QuantumCircuit(self.num_qubits)
        
        # Calculate number of parameters needed
        num_params = self.num_qubits * self.num_layers * 3  # RX, RY, RZ per qubit per layer
        params = ParameterVector('theta', num_params)
        
        param_idx = 0
        for layer in range(self.num_layers):
            # Add rotation gates with trainable parameters
            for qubit in range(self.num_qubits):
                qc.rx(params[param_idx], qubit)
                param_idx += 1
                qc.ry(params[param_idx], qubit)
                param_idx += 1
                qc.rz(params[param_idx], qubit)
                param_idx += 1
            
            # Add entanglement
            if layer < self.num_layers - 1:
                for qubit in range(self.num_qubits - 1):
                    qc.cx(qubit, qubit + 1)
                # Circular entanglement
                if self.num_qubits > 2:
                    qc.cx(self.num_qubits - 1, 0)
        
        return qc, list(params)

class HybridQuantumClassifier(nn.Module):
    """Hybrid Quantum-Classical Neural Network - FIXED VERSION"""
    
    def __init__(self, 
                 num_features: int,
                 num_qubits: int = 4,
                 num_layers: int = 2,
                 num_classes: int = 10,
                 quantum_backend: str = 'aer_simulator'):
        
        super(HybridQuantumClassifier, self).__init__()
        
        self.num_features = num_features
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        logger.info(f"Initializing Hybrid Quantum Classifier:")
        logger.info(f"  Features: {num_features}, Qubits: {num_qubits}")
        logger.info(f"  Layers: {num_layers}, Classes: {num_classes}")
        
        # Create quantum circuit
        self.quantum_circuit = self._create_quantum_circuit()
        
        # Create quantum neural network
        if QISKIT_ML_AVAILABLE:
            try:
                self.qnn = self._create_qnn_estimator(quantum_backend)
                self.quantum_layer = TorchConnector(self.qnn)
                self.use_quantum = True
                logger.info("Using real quantum layer with EstimatorQNN")
            except Exception as e:
                logger.warning(f"Quantum layer creation failed: {e}. Using classical approximation.")
                self.use_quantum = False
                self.quantum_layer = self._create_classical_quantum_approximation()
        else:
            logger.warning("Qiskit ML not available. Using classical approximation of quantum layer.")
            self.use_quantum = False
            self.quantum_layer = self._create_classical_quantum_approximation()
        
        # Classical post-processing layers (IMPROVED ARCHITECTURE)
        quantum_output_dim = self.num_qubits if self.use_quantum else 32
        
        self.classical_layers = nn.Sequential(
            nn.Linear(quantum_output_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights properly
        self._initialize_weights()
        
        logger.info("Hybrid quantum classifier initialized successfully!")
    
    def _initialize_weights(self):
        """Proper weight initialization"""
        for m in self.classical_layers:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _create_quantum_circuit(self) -> QuantumCircuit:
        """Create the complete quantum circuit"""
        
        # Feature encoding circuit
        feature_map = QuantumFeatureMap(
            num_features=self.num_features,
            num_qubits=self.num_qubits,
            reps=2  # Increased reps for better encoding
        )
        encoding_circuit, encoding_params = feature_map.create_angle_encoding()
        
        # Variational circuit
        vqc = VariationalQuantumCircuit(
            num_qubits=self.num_qubits,
            num_layers=self.num_layers
        )
        ansatz_circuit, ansatz_params = vqc.create_ansatz()
        
        # Combine circuits
        complete_circuit = QuantumCircuit(self.num_qubits)
        complete_circuit.compose(encoding_circuit, inplace=True)
        complete_circuit.compose(ansatz_circuit, inplace=True)
        
        # Store parameter information
        self.encoding_params = encoding_params
        self.ansatz_params = ansatz_params
        
        logger.info(f"Quantum circuit created:")
        logger.info(f"  Encoding params: {len(encoding_params)}")
        logger.info(f"  Variational params: {len(ansatz_params)}")
        logger.info(f"  Circuit depth: {complete_circuit.depth()}")
        
        return complete_circuit
    
    def _create_qnn_estimator(self, backend_name: str):
        """Create EstimatorQNN (new Qiskit ML API)"""
        
        # Create observables for each qubit
        observables = []
        for i in range(self.num_qubits):
            pauli_string = ['I'] * self.num_qubits
            pauli_string[i] = 'Z'
            observable = SparsePauliOp([''.join(pauli_string)])
            observables.append(observable)
        
        # Create backend
        if backend_name == 'aer_simulator':
            from qiskit_aer.primitives import Estimator as AerEstimator
            estimator = AerEstimator(run_options={"shots": 1024})
        else:
            estimator = Estimator()
        
        # Create EstimatorQNN
        qnn = EstimatorQNN(
            circuit=self.quantum_circuit,
            observables=observables,
            input_params=self.encoding_params,
            weight_params=self.ansatz_params,
            estimator=estimator
        )
        
        return qnn
    
    def _create_classical_quantum_approximation(self):
        """Create classical neural network that approximates quantum behavior"""
        return nn.Sequential(
            nn.Linear(self.num_features, 64),
            nn.Tanh(),  # Tanh mimics quantum oscillations
            nn.Linear(64, 32),
            nn.Tanh()
        )
    
    def forward(self, x):
        """Forward pass through hybrid quantum-classical network"""
        
        # Ensure input has correct shape
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Pad or truncate features to match quantum circuit requirements
        if self.use_quantum:
            expected_features = len(self.encoding_params)
        else:
            expected_features = self.num_features
        
        if x.shape[1] < expected_features:
            # Pad with zeros
            padding = torch.zeros(batch_size, expected_features - x.shape[1], device=x.device)
            x = torch.cat([x, padding], dim=1)
        elif x.shape[1] > expected_features:
            # Truncate
            x = x[:, :expected_features]
        
        # Pass through quantum layer
        try:
            quantum_output = self.quantum_layer(x)
        except Exception as e:
            logger.warning(f"Quantum layer forward pass failed: {e}. Using fallback.")
            # Fallback to classical approximation
            quantum_output = self._create_classical_quantum_approximation().to(x.device)(x)
        
        # Pass through classical layers
        output = self.classical_layers(quantum_output)
        
        return output

class QuantumCircuitAnalyzer:
    """Analyzes and visualizes quantum circuits"""
    
    @staticmethod
    def analyze_circuit(circuit: QuantumCircuit) -> dict:
        """Analyze quantum circuit properties"""
        
        analysis = {
            'num_qubits': circuit.num_qubits,
            'depth': circuit.depth(),
            'num_parameters': len(circuit.parameters),
            'gate_counts': dict(circuit.count_ops()),
            'num_gates': sum(circuit.count_ops().values())
        }
        
        return analysis
    
    @staticmethod
    def print_circuit_info(classifier: HybridQuantumClassifier):
        """Print detailed information about the quantum circuit"""
        
        print("\n" + "="*50)
        print("QUANTUM CIRCUIT ANALYSIS")
        print("="*50)
        
        analysis = QuantumCircuitAnalyzer.analyze_circuit(classifier.quantum_circuit)
        
        print(f"Number of qubits: {analysis['num_qubits']}")
        print(f"Circuit depth: {analysis['depth']}")
        print(f"Total parameters: {analysis['num_parameters']}")
        print(f"  - Encoding parameters: {len(classifier.encoding_params)}")
        print(f"  - Variational parameters: {len(classifier.ansatz_params)}")
        print(f"Total gates: {analysis['num_gates']}")
        
        print("\nGate counts:")
        for gate, count in analysis['gate_counts'].items():
            print(f"  {gate}: {count}")
        
        print(f"\nUsing quantum layer: {classifier.use_quantum}")
        print("="*50)

# Example usage and testing
if __name__ == "__main__":
    
    # Test quantum circuit creation
    print("Testing Quantum Circuit Creation...")
    
    try:
        # Create hybrid quantum classifier
        classifier = HybridQuantumClassifier(
            num_features=Config.REDUCED_DIM,
            num_qubits=Config.NUM_QUBITS,
            num_layers=Config.NUM_LAYERS,
            num_classes=10,
            quantum_backend=Config.QUANTUM_BACKEND
        )
        
        # Analyze circuit
        QuantumCircuitAnalyzer.print_circuit_info(classifier)
        
        # Test forward pass
        test_input = torch.randn(4, Config.REDUCED_DIM)
        print(f"\nTesting forward pass with input shape: {test_input.shape}")
        
        output = classifier(test_input)
        print(f"Output shape: {output.shape}")
        print("Quantum circuit test passed!")
        
    except Exception as e:
        logger.error(f"Error in quantum circuit test: {e}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()