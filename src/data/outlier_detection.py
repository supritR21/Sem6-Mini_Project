"""
Outlier Detection Module
Statistical and ML-based outlier detection and handling.
"""

import numpy as np
import logging
from typing import Tuple, Optional
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope

logger = logging.getLogger(__name__)


class OutlierDetector:
    """Detect and handle outliers in feature data."""
    
    def __init__(self, contamination: float = 0.1):
        """
        Initialize outlier detector.
        
        Args:
            contamination: Expected proportion of outliers (0-1)
        """
        self.contamination = contamination
        logger.info(f"Initialized OutlierDetector (contamination={contamination})")
        
    def detect_iqr(
        self,
        data: np.ndarray,
        multiplier: float = 1.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect outliers using Interquartile Range (IQR) method.
        
        Outliers are values beyond:
        - Q1 - multiplier * IQR
        - Q3 + multiplier * IQR
        
        Args:
            data: Shape (N, feature_dim) or (N,)
            multiplier: IQR multiplier for bounds
            
        Returns:
            (outlier_mask, cleaned_data)
        """
        logger.info(f"Detecting outliers using IQR method (multiplier={multiplier})")
        
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
            
        outlier_mask = np.zeros(len(data), dtype=bool)
        cleaned_data = data.copy()
        
        for i in range(data.shape[1]):
            col = data[:, i]
            
            Q1 = np.percentile(col, 25)
            Q3 = np.percentile(col, 75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            mask = (col < lower_bound) | (col > upper_bound)
            outlier_mask |= mask
            
            # Replace outliers with median
            if np.any(mask):
                median = np.median(col[~mask])
                cleaned_data[mask, i] = median
                
        logger.info(f"Detected {np.sum(outlier_mask)} outliers ({100*np.sum(outlier_mask)/len(data):.2f}%)")
        
        return outlier_mask, cleaned_data
        
    def detect_zscore(
        self,
        data: np.ndarray,
        threshold: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect outliers using Z-score method.
        
        Outliers are values with |z-score| > threshold
        
        Args:
            data: Shape (N, feature_dim) or (N,)
            threshold: Z-score threshold
            
        Returns:
            (outlier_mask, cleaned_data)
        """
        logger.info(f"Detecting outliers using Z-score method (threshold={threshold})")
        
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
            
        outlier_mask = np.zeros(len(data), dtype=bool)
        cleaned_data = data.copy()
        
        for i in range(data.shape[1]):
            col = data[:, i]
            mean = np.mean(col)
            std = np.std(col)
            
            z_scores = np.abs((col - mean) / (std + 1e-8))
            mask = z_scores > threshold
            outlier_mask |= mask
            
            # Replace outliers with mean
            if np.any(mask):
                cleaned_data[mask, i] = mean
                
        logger.info(f"Detected {np.sum(outlier_mask)} outliers ({100*np.sum(outlier_mask)/len(data):.2f}%)")
        
        return outlier_mask, cleaned_data
        
    def detect_isolation_forest(
        self,
        data: np.ndarray,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect outliers using Isolation Forest (unsupervised ML).
        
        Good for high-dimensional data.
        
        Args:
            data: Shape (N, feature_dim)
            random_state: Random seed
            
        Returns:
            (outlier_mask, cleaned_data)
        """
        logger.info("Detecting outliers using Isolation Forest")
        
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
            
        model = IsolationForest(
            contamination=self.contamination,
            random_state=random_state,
            n_jobs=-1
        )
        
        predictions = model.fit_predict(data)
        outlier_mask = predictions == -1
        
        cleaned_data = data.copy()
        
        # Replace outliers with column mean
        for i in range(data.shape[1]):
            if np.any(outlier_mask):
                median = np.median(data[~outlier_mask, i])
                cleaned_data[outlier_mask, i] = median
                
        logger.info(f"Detected {np.sum(outlier_mask)} outliers ({100*np.sum(outlier_mask)/len(data):.2f}%)")
        
        return outlier_mask, cleaned_data
        
    def detect_robust_covariance(
        self,
        data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect outliers using Robust Covariance method.
        
        Good for Gaussian-distributed data with outliers.
        
        Args:
            data: Shape (N, feature_dim)
            
        Returns:
            (outlier_mask, cleaned_data)
        """
        logger.info("Detecting outliers using Robust Covariance")
        
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
            
        model = EllipticEnvelope(
            contamination=self.contamination,
            random_state=42
        )
        
        predictions = model.fit_predict(data)
        outlier_mask = predictions == -1
        
        cleaned_data = data.copy()
        
        # Replace outliers with median
        for i in range(data.shape[1]):
            if np.any(outlier_mask):
                median = np.median(data[~outlier_mask, i])
                cleaned_data[outlier_mask, i] = median
                
        logger.info(f"Detected {np.sum(outlier_mask)} outliers ({100*np.sum(outlier_mask)/len(data):.2f}%)")
        
        return outlier_mask, cleaned_data
        
    def handle_temporal_outliers(
        self,
        sequence: np.ndarray,
        window_size: int = 5
    ) -> np.ndarray:
        """
        Handle outliers in temporal sequences.
        
        Use local statistical properties.
        
        Args:
            sequence: Shape (seq_len, feature_dim)
            window_size: Local window size
            
        Returns:
            Cleaned sequence
        """
        logger.info(f"Handling temporal outliers (window={window_size})")
        
        cleaned = sequence.copy()
        
        for i in range(window_size, len(sequence) - window_size):
            # Get local window
            window = sequence[i-window_size:i+window_size+1]
            
            # Calculate local statistics
            center = sequence[i]
            mean = np.mean(window, axis=0)
            std = np.std(window, axis=0)
            
            # Check if center is outlier
            z_scores = np.abs((center - mean) / (std + 1e-8))
            
            if np.any(z_scores > 2.5):
                # Replace with mean
                cleaned[i] = mean
                
        return cleaned


class AnomalyDetector:
    """Detect anomalous behavior patterns."""
    
    @staticmethod
    def detect_sudden_changes(
        sequence: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Detect sudden changes in sequences.
        
        Args:
            sequence: Time series data
            threshold: Change threshold
            
        Returns:
            Anomaly mask
        """
        if len(sequence) < 2:
            return np.zeros(len(sequence), dtype=bool)
            
        # Calculate frame-to-frame changes
        changes = np.abs(np.diff(sequence, axis=0))
        
        # Normalize changes
        std_change = np.std(changes, axis=0)
        normalized_changes = changes / (std_change + 1e-8)
        
        # Detect large changes
        max_changes = np.max(normalized_changes, axis=1)
        anomalies = max_changes > threshold
        
        # Pad first frame
        anomalies = np.concatenate([[False], anomalies])
        
        return anomalies
        
    @staticmethod
    def detect_stasis(
        sequence: np.ndarray,
        threshold: float = 0.001,
        duration_frames: int = 30
    ) -> np.ndarray:
        """
        Detect periods of stasis (little to no variation).
        
        Can indicate sensor malfunction or fixation.
        
        Args:
            sequence: Time series data
            threshold: Variance threshold
            duration_frames: Min frames for stasis
            
        Returns:
            Stasis mask
        """
        if len(sequence) < duration_frames:
            return np.zeros(len(sequence), dtype=bool)
            
        stasis_mask = np.zeros(len(sequence), dtype=bool)
        
        for i in range(len(sequence) - duration_frames):
            window = sequence[i:i+duration_frames]
            variance = np.var(window, axis=0)
            
            if np.all(variance < threshold):
                stasis_mask[i:i+duration_frames] = True
                
        return stasis_mask


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Outlier Detection Module")
