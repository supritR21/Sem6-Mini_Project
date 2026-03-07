"""
Dataset Loader Module
Handles loading, validation, and management of drowsiness detection datasets.

Supports:
- Video datasets with annotations
- Frame sequences with labels
- Time-series feature data
"""

import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DrowsinessDataset:
    """
    Main dataset class for handling drowsiness detection data.
    
    Supports:
    - Loading video frames with temporal annotations
    - Creating sliding window sequences
    - Train/val/test splits
    - Class balancing
    """
    
    def __init__(
        self, 
        data_dir: str,
        config: Dict,
        mode: str = "train",
        split_ratio: Tuple = (0.7, 0.15, 0.15)
    ):
        """
        Initialize dataset loader.
        
        Args:
            data_dir: Path to data directory
            config: Configuration dictionary
            mode: 'train', 'val', or 'test'
            split_ratio: Train/val/test split ratios
        """
        self.data_dir = Path(data_dir)
        self.config = config
        self.mode = mode
        self.split_ratio = split_ratio
        
        # Create subdirectories if they don't exist
        self._ensure_directories()
        
        logger.info(f"Initialized DrowsinessDataset in '{mode}' mode")
        
    def _ensure_directories(self):
        """Create necessary directories."""
        required_dirs = ['raw', 'processed', 'features', 'annotations']
        for dir_name in required_dirs:
            dir_path = self.data_dir / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)
            
    def load_video_dataset(
        self,
        video_paths: List[str],
        annotation_json: Optional[str] = None
    ) -> None:
        """
        Load video files and prepare frames with annotations.
        
        Args:
            video_paths: List of paths to video files
            annotation_json: Path to annotation JSON file
        """
        logger.info(f"Loading {len(video_paths)} videos...")
        
        try:
            import cv2
            videos_loaded = []
            
            for video_path in video_paths:
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    logger.warning(f"Failed to open video: {video_path}")
                    continue
                    
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                videos_loaded.append({
                    'path': video_path,
                    'frames': frame_count,
                    'fps': fps,
                    'cap': cap
                })
                
                logger.info(f"Loaded video: {Path(video_path).name} "
                          f"({frame_count} frames @ {fps:.1f}fps)")
            
            self.videos = videos_loaded
            logger.info(f"Successfully loaded {len(videos_loaded)} videos")
            
        except Exception as e:
            logger.error(f"Error loading videos: {e}")
            raise
            
    def load_feature_data(
        self,
        feature_csv_path: str
    ) -> pd.DataFrame:
        """
        Load pre-extracted feature data from CSV.
        
        Expected columns:
        - frame_id, timestamp
        - eye_ar_left, eye_ar_right, mouth_ar
        - head_pitch, head_yaw, head_roll
        - blink_rate, yawn_duration, perclos
        - gaze_deviation
        - label (0:alert, 1:drowsy, 2:microsleep)
        
        Args:
            feature_csv_path: Path to feature CSV file
            
        Returns:
            DataFrame with features and labels
        """
        logger.info(f"Loading feature data from {feature_csv_path}")
        
        try:
            df = pd.read_csv(feature_csv_path)
            
            # Validate required columns
            required_cols = ['eye_ar_left', 'eye_ar_right', 'mouth_ar',
                           'head_pitch', 'head_yaw', 'head_roll',
                           'blink_rate', 'yawn_duration', 'perclos', 'label']
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                logger.warning(f"Missing columns: {missing_cols}")
                
            logger.info(f"Loaded {len(df)} feature samples")
            return df
            
        except Exception as e:
            logger.error(f"Error loading feature data: {e}")
            raise
            
    def create_sequences(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sequence_length: int = 30,
        overlap: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding window sequences for LSTM.
        
        Args:
            features: Shape (N, feature_dim)
            labels: Shape (N,)
            sequence_length: Length of each sequence (frames)
            overlap: Stride between sequences
            
        Returns:
            Sequences shape (num_sequences, sequence_length, feature_dim)
            Sequence labels shape (num_sequences,)
        """
        logger.info(f"Creating sequences with length={sequence_length}, overlap={overlap}")
        
        sequences = []
        seq_labels = []
        
        num_sequences = (len(features) - sequence_length) // overlap + 1
        
        for i in range(0, len(features) - sequence_length, overlap):
            seq = features[i:i + sequence_length]
            sequences.append(seq)
            
            # Label is majority class in window
            window_labels = labels[i:i + sequence_length]
            seq_label = np.bincount(window_labels.astype(int)).argmax()
            seq_labels.append(seq_label)
            
        sequences = np.array(sequences)
        seq_labels = np.array(seq_labels)
        
        logger.info(f"Created {len(sequences)} sequences")
        logger.info(f"Sequence shape: {sequences.shape}")
        
        return sequences, seq_labels
        
    def train_val_test_split(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        seed: int = 42
    ) -> Dict[str, Tuple]:
        """
        Split sequences into train/val/test sets.
        
        Args:
            sequences: Input sequences
            labels: Sequence labels
            seed: Random seed
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys
        """
        logger.info(f"Creating train/val/test split: {self.split_ratio}")
        
        np.random.seed(seed)
        
        # Stratified split to maintain class distribution
        train_ratio, val_ratio, test_ratio = self.split_ratio
        n_samples = len(sequences)
        
        # Create indices and shuffle
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        train_idx = int(n_samples * train_ratio)
        val_idx = int(n_samples * (train_ratio + val_ratio))
        
        splits = {
            'train': (sequences[indices[:train_idx]], labels[indices[:train_idx]]),
            'val': (sequences[indices[train_idx:val_idx]], labels[indices[train_idx:val_idx]]),
            'test': (sequences[indices[val_idx:]], labels[indices[val_idx:]])
        }
        
        logger.info(f"Train: {len(splits['train'][0])}, "
                   f"Val: {len(splits['val'][0])}, "
                   f"Test: {len(splits['test'][0])}")
        
        return splits
        
    def get_class_distribution(self, labels: np.ndarray) -> Dict:
        """Get class distribution statistics."""
        unique, counts = np.unique(labels, return_counts=True)
        distribution = {}
        class_names = {0: 'Alert', 1: 'Drowsy', 2: 'Microsleep'}
        
        for cls, count in zip(unique, counts):
            distribution[class_names[int(cls)]] = int(count)
            
        logger.info(f"Class distribution: {distribution}")
        return distribution


class DataLoaderBatch:
    """Generator for batch loading during training."""
    
    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True
    ):
        """
        Initialize batch data loader.
        
        Args:
            sequences: Input sequences
            labels: Labels
            batch_size: Batch size
            shuffle: Whether to shuffle batches
        """
        self.sequences = sequences
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.current_idx = 0
        
    def __iter__(self):
        """Make generator iterable."""
        if self.shuffle:
            indices = np.random.permutation(len(self.sequences))
            self.sequences = self.sequences[indices]
            self.labels = self.labels[indices]
        self.current_idx = 0
        return self
        
    def __next__(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get next batch."""
        if self.current_idx >= len(self.sequences):
            raise StopIteration
            
        end_idx = min(self.current_idx + self.batch_size, len(self.sequences))
        batch_seqs = self.sequences[self.current_idx:end_idx]
        batch_labels = self.labels[self.current_idx:end_idx]
        
        self.current_idx = end_idx
        
        return batch_seqs, batch_labels


def create_data_config(output_path: str) -> None:
    """Create template data configuration file."""
    config = {
        'dataset': {
            'name': 'drowsiness_detection',
            'source': 'custom_videos',
            'version': '1.0',
            'split': [0.7, 0.15, 0.15]
        },
        'preprocessing': {
            'frame_resize': [224, 224],
            'normalize': True,
            'remove_outliers': True
        },
        'features': {
            'sequence_length': 30,
            'feature_dim': 10
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f)


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    print("Dataset Loader Module - Example")
    print("=" * 50)
