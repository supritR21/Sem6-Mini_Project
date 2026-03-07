"""
Training Script
Complete training pipeline for drowsiness detection model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Tuple
import logging
from datetime import datetime

from src.data import DrowsinessDataset, FeaturePreprocessor
from src.models import LSTMTemporalModel, CombinedLoss
from src.utils import setup_logger, MetricsCalculator, MetricsTracker, ExperimentLogger

logger = logging.getLogger(__name__)


class Trainer:
    """Model trainer."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: Dict,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        experiment_dir: Path = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to use
            experiment_dir: Directory for experiment tracking
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Experiment tracking
        self.experiment_dir = Path(experiment_dir or './experiments/default')
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.exp_logger = ExperimentLogger(self.experiment_dir)
        
        # Loss function
        loss_config = config.get('model', {}).get('loss', {})
        self.criterion = CombinedLoss(
            classification_loss=loss_config.get('function', 'focal'),
            use_temporal=True,
            lambda_temporal=0.1
        )
        
        # Optimizer
        opt_config = config.get('model', {}).get('optimizer', {})
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=opt_config.get('learning_rate', 0.001),
            weight_decay=opt_config.get('weight_decay', 0.0001)
        )
        
        # LR scheduler
        lr_schedule = config.get('training', {}).get('learning_rate_schedule', {})
        if lr_schedule.get('type') == 'cosine_annealing':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config.get('training', {}).get('num_epochs', 100),
                eta_min=lr_schedule.get('min_lr', 0.00001)
            )
        else:
            self.scheduler = None
        
        # Metrics tracking
        self.metrics_tracker = MetricsTracker()
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        
        logger.info("Initialized Trainer")
        
    def train_epoch(self, epoch: int) -> Dict:
        """
        Train for one epoch.
        
        Args:
            epoch: Epoch number
            
        Returns:
            Training metrics
        """
        self.model.train()
        
        total_loss = 0
        all_preds = []
        all_targets = []
        
        for batch_idx, (sequences, labels) in enumerate(self.train_loader):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(sequences)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('training', {}).get('gradient_clipping', {}).get('enabled', True):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.get('training', {}).get('gradient_clipping', {}).get('max_norm', 1.0)
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Predictions
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().detach().numpy())
            all_targets.extend(labels.cpu().detach().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Epoch {epoch} [{batch_idx + 1}/{len(self.train_loader)}], "
                           f"Loss: {loss.item():.4f}")
        
        # Calculate metrics
        metrics = MetricsCalculator.calculate_all(
            np.array(all_targets),
            np.array(all_preds)
        )
        metrics['loss'] = total_loss / len(self.train_loader)
        
        return metrics
        
    def validate(self, epoch: int) -> Dict:
        """
        Validate model.
        
        Args:
            epoch: Epoch number
            
        Returns:
            Validation metrics
        """
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for sequences, labels in self.val_loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(sequences)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                # Predictions and probabilities
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
        
        # Calculate metrics
        all_probs = np.concatenate(all_probs, axis=0)
        metrics = MetricsCalculator.calculate_all(
            np.array(all_targets),
            np.array(all_preds),
            all_probs
        )
        metrics['loss'] = total_loss / len(self.val_loader)
        
        return metrics
        
    def train(self):
        """Run full training loop."""
        num_epochs = self.config.get('training', {}).get('num_epochs', 100)
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.metrics_tracker.add_train_metrics(epoch, train_metrics)
            
            # Validate
            val_metrics = self.validate(epoch)
            self.metrics_tracker.add_val_metrics(epoch, val_metrics)
            
            # Log metrics
            self.exp_logger.log_epoch(epoch, {
                'train': train_metrics,
                'val': val_metrics
            })
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step()
            
            # Check for best model
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self._save_checkpoint(epoch, val_metrics, is_best=True)
                logger.info(f"New best model at epoch {epoch}: F1 = {val_metrics['f1']:.4f}")
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.get('training', {}).get('validation_frequency', 10) == 0:
                self._save_checkpoint(epoch, val_metrics)
            
            # Early stopping
            early_stopping_config = self.config.get('validation', {}).get('early_stopping', {})
            if early_stopping_config.get('enabled', False):
                patience = early_stopping_config.get('patience', 15)
                if epoch - self.best_epoch > patience:
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
            
            # Log summary
            logger.info(f"Epoch {epoch}: "
                       f"Train F1={train_metrics['f1']:.4f}, "
                       f"Val F1={val_metrics['f1']:.4f}")
    
    def _save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint_dir = self.experiment_dir / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        if is_best:
            path = checkpoint_dir / 'best_model.pt'
        else:
            path = checkpoint_dir / f'checkpoint_epoch_{epoch:03d}.pt'
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")


def load_and_prepare_data(config: Dict) -> Tuple:
    """
    Load and prepare data.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    logger.info("Loading data...")
    
    data_dir = Path(config.get('data_dir', './data'))
    feature_csv = data_dir / 'features' / 'features.csv'
    
    if not feature_csv.exists():
        logger.error(f"Feature file not found: {feature_csv}")
        raise FileNotFoundError(f"Expected feature file at {feature_csv}")
    
    # Load features
    dataset = DrowsinessDataset(data_dir, config)
    df = dataset.load_feature_data(str(feature_csv))
    
    # Extract features and labels
    feature_cols = ['eye_ar_left', 'eye_ar_right', 'mouth_ar',
                   'head_pitch', 'head_yaw', 'head_roll',
                   'blink_rate', 'yawn_duration', 'perclos', 'gaze_deviation']
    
    features = df[feature_cols].values.astype(np.float32)
    labels = df['label'].values.astype(np.int64)
    
    # Preprocessing
    preprocessor = FeaturePreprocessor()
    features = preprocessor.normalize_features(features, method='z_score')
    features = preprocessor.smooth_features(features, window_size=5)
    features = preprocessor.remove_outliers(features, method='iqr')
    
    # Create sequences
    seq_len = config.get('temporal', {}).get('sequence_length', 30)
    stride = config.get('temporal', {}).get('sliding_window_step', 5)
    sequences, seq_labels = dataset.create_sequences(features, labels, seq_len, stride)
    
    # Split data
    splits = dataset.train_val_test_split(sequences, seq_labels)
    
    # Create dataloaders
    batch_size = config.get('training', {}).get('batch_size', 32)
    
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(splits['train'][0]),
            torch.from_numpy(splits['train'][1])
        ),
        batch_size=batch_size,
        shuffle=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(splits['val'][0]),
            torch.from_numpy(splits['val'][1])
        ),
        batch_size=batch_size,
        shuffle=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(splits['test'][0]),
            torch.from_numpy(splits['test'][1])
        ),
        batch_size=batch_size,
        shuffle=False
    )
    
    logger.info(f"Data loaded: Train={len(splits['train'][0])}, "
               f"Val={len(splits['val'][0])}, "
               f"Test={len(splits['test'][0])}")
    
    return train_loader, val_loader, test_loader


def main():
    """Main training routine."""
    # Setup logging
    setup_logger("train", log_dir="./logs")
    logger.info("="*50)
    logger.info("DROWSINESS DETECTION MODEL TRAINING")
    logger.info("="*50)
    
    # Load configs
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    
    with open('configs/training_config.yaml', 'r') as f:
        train_config = yaml.safe_load(f)
    
    # Merge configs
    config = {**model_config, **train_config}
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create experiment directory
    experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    experiment_dir = Path('./experiments') / experiment_name
    
    # Load data
    try:
        train_loader, val_loader, test_loader = load_and_prepare_data(config.get('model', {}))
    except FileNotFoundError:
        logger.warning("Feature file not found. Please run preprocessing first.")
        logger.info("You can prepare sample data using:")
        logger.info("  1. Extract facial landmarks with MediaPipe")
        logger.info("  2. Compute features (EAR, MAR, head pose, etc.)")
        logger.info("  3. Save to CSV with columns: eye_ar_left, eye_ar_right, mouth_ar, ... label")
        return
    
    # Create model
    model = LSTMTemporalModel(config.get('model', {}))
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.get('training', {}),
        device=device,
        experiment_dir=experiment_dir
    )
    
    # Train
    trainer.train()
    
    logger.info(f"Training completed. Best F1: {trainer.best_val_f1:.4f} at epoch {trainer.best_epoch}")
    logger.info(f"Results saved to {experiment_dir}")


if __name__ == "__main__":
    main()
