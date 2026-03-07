"""
Inference Engine Module
Real-time model inference and prediction.
"""

import torch
import numpy as np
from typing import Optional, Tuple, Dict, List
import logging
from collections import deque

logger = logging.getLogger(__name__)


class SlidingWindowBuffer:
    """
    Sliding window buffer for temporal sequences.
    
    Maintains fixed-size buffer of features,
    automatically creates sequences for model inference.
    """
    
    def __init__(self, window_size: int = 30, feature_dim: int = 10):
        """
        Initialize buffer.
        
        Args:
            window_size: Size of sliding window
            feature_dim: Feature dimension
        """
        self.window_size = window_size
        self.feature_dim = feature_dim
        self.buffer = deque(maxlen=window_size)
        
    def add(self, feature_vector: np.ndarray) -> bool:
        """
        Add feature vector to buffer.
        
        Args:
            feature_vector: Shape (feature_dim,)
            
        Returns:
            True if buffer is full
        """
        if len(feature_vector) != self.feature_dim:
            logger.warning(f"Feature vector size mismatch: "
                          f"expected {self.feature_dim}, got {len(feature_vector)}")
            return False
            
        self.buffer.append(feature_vector)
        return len(self.buffer) == self.window_size
        
    def get_sequence(self) -> Optional[np.ndarray]:
        """
        Get current sequence.
        
        Returns:
            Sequence array (window_size, feature_dim) or None if not full
        """
        if len(self.buffer) < self.window_size:
            return None
            
        return np.array(self.buffer)
        
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return len(self.buffer) == self.window_size
        
    def reset(self) -> None:
        """Clear buffer."""
        self.buffer.clear()


class RealtimePredictor:
    """
    Real-time inference engine for drowsiness detection.
    
    Handles:
    - Sequence buffering
    - Model inference
    - Confidence scoring
    - Temporal smoothing
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        config: Dict,
        device: str = 'cpu'
    ):
        """
        Initialize predictor.
        
        Args:
            model: PyTorch model instance
            config: Model configuration
            device: 'cpu' or 'cuda'
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # Set to eval mode
        self.model.eval()
        
        # Buffer
        feature_dim = config.get('features', {}).get('total_feature_dim', 10)
        window_size = config.get('temporal', {}).get('sequence_length', 30)
        self.buffer = SlidingWindowBuffer(window_size, feature_dim)
        
        # Prediction history for smoothing
        self.prediction_history = deque(maxlen=5)  # Keep last 5 predictions
        self.confidence_threshold = 0.5
        
        logger.info(f"Initialized RealtimePredictor on {device}")
        
    def predict(self, feature_vector: np.ndarray) -> Optional[Dict]:
        """
        Process feature vector and return prediction.
        
        Args:
            feature_vector: Shape (feature_dim,)
            
        Returns:
            Prediction dict with class, confidence, fatigue_score
        """
        # Add to buffer
        buffer_full = self.buffer.add(feature_vector)
        
        if not buffer_full:
            return None
            
        # Get sequence
        sequence = self.buffer.get_sequence()  # (window_size, feature_dim)
        
        # Convert to tensor
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)  # (1, window_size, feature_dim)
        
        # Inference
        with torch.no_grad():
            output = self.model(sequence_tensor)  # (1, num_classes)
            
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        # Store prediction
        self.prediction_history.append({
            'class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        })
        
        # Convert to fatigue score (0-100)
        # Score = P(drowsy) * 50 + P(microsleep) * 100
        fatigue_score = probabilities[1] * 50 + probabilities[2] * 100
        
        # Apply temporal smoothing
        smoothed_fatigue = self._smooth_predictions()
        
        return {
            'class': int(predicted_class),
            'class_name': ['Alert', 'Drowsy', 'Microsleep'][predicted_class],
            'confidence': float(confidence),
            'probabilities': probabilities.tolist(),
            'raw_fatigue_score': float(fatigue_score),
            'smoothed_fatigue_score': float(smoothed_fatigue)
        }
        
    def _smooth_predictions(self) -> float:
        """
        Apply temporal smoothing to predictions.
        
        Returns:
            Smoothed fatigue score
        """
        if len(self.prediction_history) == 0:
            return 0.0
            
        scores = []
        for pred in self.prediction_history:
            prob = pred['probabilities']
            score = prob[1] * 50 + prob[2] * 100
            scores.append(score)
            
        # Weighted average (recent frames more weight)
        weights = np.linspace(1, len(scores), len(scores))
        weights = weights / weights.sum()
        smoothed = np.average(scores, weights=weights)
        
        return float(smoothed)
        
    def get_confidence(self) -> float:
        """Get average confidence of recent predictions."""
        if len(self.prediction_history) == 0:
            return 0.0
            
        confidences = [p['confidence'] for p in self.prediction_history]
        return float(np.mean(confidences))
        
    def reset(self) -> None:
        """Reset predictor state."""
        self.buffer.reset()
        self.prediction_history.clear()


class BatchPredictor:
    """Batch inference for off-line analysis."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        config: Dict,
        device: str = 'cpu',
        batch_size: int = 32
    ):
        """
        Initialize batch predictor.
        
        Args:
            model: PyTorch model
            config: Configuration
            device: Device to use
            batch_size: Batch size for inference
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.batch_size = batch_size
        
        self.model.eval()
        
    def predict(self, sequences: np.ndarray) -> np.ndarray:
        """
        Batch prediction.
        
        Args:
            sequences: Shape (num_sequences, window_size, feature_dim)
            
        Returns:
            Predictions array (num_sequences, num_classes)
        """
        num_samples = len(sequences)
        all_outputs = []
        
        with torch.no_grad():
            for i in range(0, num_samples, self.batch_size):
                batch_sequences = sequences[i:i+self.batch_size]
                batch_tensor = torch.FloatTensor(batch_sequences).to(self.device)
                
                outputs = self.model(batch_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                
                all_outputs.append(probabilities.cpu().numpy())
                
        return np.concatenate(all_outputs, axis=0)


class EnsemblePredictor:
    """Ensemble prediction from multiple models."""
    
    def __init__(self, models: List[torch.nn.Module], config: Dict, device: str = 'cpu'):
        """
        Initialize ensemble.
        
        Args:
            models: List of model instances
            config: Configuration
            device: Device to use
        """
        self.models = [m.to(device) for m in models]
        self.config = config
        self.device = device
        self.weights = np.ones(len(models)) / len(models)
        
        for model in self.models:
            model.eval()
            
    def predict(self, sequence: np.ndarray) -> np.ndarray:
        """
        Ensemble prediction.
        
        Args:
            sequence: Shape (window_size, feature_dim)
            
        Returns:
            Weighted average probabilities
        """
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        predictions = []
        with torch.no_grad():
            for model in self.models:
                output = model(sequence_tensor)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                predictions.append(probs)
                
        # Weighted average
        ensemble_probs = np.average(predictions, axis=0, weights=self.weights)
        
        return ensemble_probs


def create_predictor(
    model: torch.nn.Module,
    config: Dict,
    mode: str = 'realtime',
    device: str = 'cpu'
) -> object:
    """
    Factory function for predictor creation.
    
    Args:
        model: Model instance
        config: Configuration
        mode: 'realtime' or 'batch'
        device: Device to use
        
    Returns:
        Predictor instance
    """
    if mode == 'realtime':
        return RealtimePredictor(model, config, device)
    elif mode == 'batch':
        return BatchPredictor(model, config, device)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Inference Engine Module")
