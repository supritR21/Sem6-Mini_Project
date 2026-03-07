"""
Preprocessing Module
Data cleaning, normalization, and preprocessing pipelines.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List
import logging
from scipy import signal
from sklearn.preprocessing import StandardScaler, MinMaxScaler

logger = logging.getLogger(__name__)


class FeaturePreprocessor:
    """
    Preprocessing pipeline for facial features.
    
    Operations:
    - Normalization
    - Smoothing
    - Outlier removal
    - Feature scaling
    """
    
    def __init__(self, config: dict = None):
        """Initialize preprocessor."""
        self.config = config or {}
        self.scaler = StandardScaler()
        logger.info("Initialized FeaturePreprocessor")
        
    def normalize_features(
        self,
        features: np.ndarray,
        method: str = 'z_score'
    ) -> np.ndarray:
        """
        Normalize features to zero mean and unit variance.
        
        Args:
            features: Shape (N, feature_dim)
            method: 'z_score' or 'min_max'
            
        Returns:
            Normalized features
        """
        logger.info(f"Normalizing features using {method}")
        
        if method == 'z_score':
            # Z-score normalization
            mean = np.mean(features, axis=0, keepdims=True)
            std = np.std(features, axis=0, keepdims=True) + 1e-8
            normalized = (features - mean) / std
            
        elif method == 'min_max':
            # Min-max normalization (0-1 range)
            min_val = np.min(features, axis=0, keepdims=True)
            max_val = np.max(features, axis=0, keepdims=True)
            normalized = (features - min_val) / (max_val - min_val + 1e-8)
            
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
        logger.info(f"Normalized shape: {normalized.shape}")
        return normalized
        
    def smooth_features(
        self,
        features: np.ndarray,
        window_size: int = 5,
        method: str = 'moving_average'
    ) -> np.ndarray:
        """
        Smooth feature sequences to reduce noise.
        
        Args:
            features: Shape (N, feature_dim)
            window_size: Smoothing window size
            method: 'moving_average', 'gaussian', or 'savgol'
            
        Returns:
            Smoothed features
        """
        logger.info(f"Smoothing features with {method} (window={window_size})")
        
        smoothed = np.zeros_like(features)
        
        for i in range(features.shape[1]):
            if method == 'moving_average':
                smoothed[:, i] = self._moving_average(features[:, i], window_size)
                
            elif method == 'gaussian':
                smoothed[:, i] = self._gaussian_smooth(features[:, i], window_size)
                
            elif method == 'savgol':
                # Savitzky-Golay filter
                if len(features) > window_size:
                    smoothed[:, i] = signal.savgol_filter(
                        features[:, i], 
                        window_size, 
                        3,  # polynomial order
                        mode='nearest'
                    )
                else:
                    smoothed[:, i] = features[:, i]
            else:
                raise ValueError(f"Unknown smoothing method: {method}")
                
        logger.info(f"Smoothed shape: {smoothed.shape}")
        return smoothed
        
    @staticmethod
    def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
        """Apply moving average."""
        kernel = np.ones(window) / window
        return np.convolve(arr, kernel, mode='same')
        
    @staticmethod
    def _gaussian_smooth(arr: np.ndarray, sigma: float) -> np.ndarray:
        """Apply Gaussian smoothing."""
        return signal.gaussian_filter1d(arr, sigma=sigma)
        
    def remove_outliers(
        self,
        features: np.ndarray,
        method: str = 'iqr',
        threshold: float = 1.5
    ) -> np.ndarray:
        """
        Remove outliers using statistical methods.
        
        Args:
            features: Shape (N, feature_dim)
            method: 'iqr', 'zscore', or 'isolation_forest'
            threshold: Outlier threshold
            
        Returns:
            Cleaned features with outliers set to median
        """
        logger.info(f"Removing outliers using {method}")
        
        cleaned = features.copy()
        n_outliers = 0
        
        for i in range(features.shape[1]):
            col = features[:, i]
            
            if method == 'iqr':
                Q1 = np.percentile(col, 25)
                Q3 = np.percentile(col, 75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outlier_mask = (col < lower_bound) | (col > upper_bound)
                
            elif method == 'zscore':
                mean = np.mean(col)
                std = np.std(col)
                outlier_mask = np.abs((col - mean) / (std + 1e-8)) > threshold
                
            else:
                raise ValueError(f"Unknown outlier method: {method}")
                
            # Replace outliers with median
            if np.any(outlier_mask):
                median = np.median(col[~outlier_mask])
                cleaned[outlier_mask, i] = median
                n_outliers += np.sum(outlier_mask)
                
        logger.info(f"Detected and replaced {n_outliers} outliers")
        return cleaned
        
    def handle_missing_values(
        self,
        features: np.ndarray,
        method: str = 'interpolate'
    ) -> np.ndarray:
        """
        Handle missing values (NaN, inf).
        
        Args:
            features: Feature array
            method: 'interpolate', 'forward_fill', or 'drop'
            
        Returns:
            Features with missing values handled
        """
        logger.info(f"Handling missing values using {method}")
        
        df = pd.DataFrame(features)
        
        if method == 'interpolate':
            df = df.interpolate(method='linear', fill_value='extrapolate')
            
        elif method == 'forward_fill':
            df = df.fillna(method='ffill').fillna(method='bfill')
            
        elif method == 'drop':
            df = df.dropna()
            
        # Replace inf values
        df = df.replace([np.inf, -np.inf], np.nan).fillna(method='bfill').fillna(method='ffill')
        
        return df.values


class TemporalPreprocessor:
    """Preprocessing for temporal sequences."""
    
    @staticmethod
    def create_sliding_windows(
        data: np.ndarray,
        window_size: int,
        stride: int = 1
    ) -> np.ndarray:
        """
        Create sliding windows from time series data.
        
        Args:
            data: Shape (N, feature_dim) or (N,)
            window_size: Size of each window
            stride: Step between windows
            
        Returns:
            Windows shape (num_windows, window_size, ...)
        """
        windows = []
        
        for i in range(0, len(data) - window_size + 1, stride):
            windows.append(data[i:i + window_size])
            
        return np.array(windows)
        
    @staticmethod
    def temporal_augmentation(
        sequences: np.ndarray,
        augment_types: List[str] = None
    ) -> np.ndarray:
        """
        Apply temporal augmentation to sequences.
        
        Args:
            sequences: Shape (num_seqs, seq_len, feature_dim)
            augment_types: List of augmentation types
            
        Returns:
            Augmented sequences
        """
        if augment_types is None:
            augment_types = ['temporal_jitter', 'feature_noise']
            
        augmented = sequences.copy()
        
        for aug_type in augment_types:
            if aug_type == 'temporal_jitter':
                # Random time shifting
                shift = np.random.randint(-2, 3, size=1)[0]
                augmented = np.roll(augmented, shift, axis=1)
                
            elif aug_type == 'feature_noise':
                # Add Gaussian noise
                noise = np.random.normal(0, 0.01, augmented.shape)
                augmented = augmented + noise
                
            elif aug_type == 'temporal_dropout':
                # Randomly drop time steps
                mask = np.random.rand(*augmented.shape) > 0.1
                augmented = augmented * mask
                
        return augmented


def create_preprocessing_pipeline(config: dict) -> dict:
    """Create preprocessing pipeline with configuration."""
    return {
        'feature_preprocessor': FeaturePreprocessor(config.get('preprocessing', {})),
        'temporal_preprocessor': TemporalPreprocessor(),
        'config': config
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Preprocessing Module")
