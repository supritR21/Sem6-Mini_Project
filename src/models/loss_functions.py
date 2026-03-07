"""
Custom Loss Functions
Specialized loss functions for drowsiness detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(pt) = -alpha * (1 - pt)^gamma * log(pt)
    
    Reduces weight of easy examples, focuses on hard negatives.
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor (0-1), typically 0.25
            gamma: Focusing parameter, typically 2.0
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
            
        Returns:
            Focal loss value
        """
        # Get probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get class probabilities
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = p.gather(1, targets.view(-1, 1)).squeeze(1)
        
        # Focal loss
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss
        
        return focal_loss.mean()


class DrowsinessWeightedLoss(nn.Module):
    """
    Custom weighted loss for drowsiness detection.
    
    Assigns different weights to different classes:
    - Alert (class 0): weight = 1.0
    - Drowsy (class 1): weight = 2.0
    - Microsleep (class 2): weight = 3.0 (most critical)
    """
    
    def __init__(self, class_weights: Optional[dict] = None):
        """
        Initialize weighted loss.
        
        Args:
            class_weights: Dict mapping class indices to weights
        """
        super().__init__()
        
        if class_weights is None:
            # Default weights - drowsiness more critical than alert
            self.class_weights = torch.tensor([1.0, 2.0, 3.0])
        else:
            self.class_weights = torch.tensor([
                class_weights.get(0, 1.0),
                class_weights.get(1, 2.0),
                class_weights.get(2, 3.0)
            ])
            
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted loss.
        
        Args:
            inputs: Logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
            
        Returns:
            Weighted loss value
        """
        # Move weights to same device as inputs
        weights = self.class_weights.to(inputs.device)
        
        # Compute cross entropy with weights
        loss = F.cross_entropy(
            inputs,
            targets,
            weight=weights,
            reduction='mean'
        )
        
        return loss


class TemporalConsistencyLoss(nn.Module):
    """
    Loss for encouraging temporal consistency in predictions.
    
    Encourages smooth transitions in predictions over time.
    """
    
    def __init__(self, lambda_temporal: float = 0.1):
        """
        Initialize temporal consistency loss.
        
        Args:
            lambda_temporal: Weight for temporal consistency term
        """
        super().__init__()
        self.lambda_temporal = lambda_temporal
        
    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal consistency loss.
        
        Args:
            predictions: Shape (batch_size, seq_len, num_classes)
            
        Returns:
            Temporal consistency loss
        """
        if len(predictions.shape) != 3:
            return torch.tensor(0.0, device=predictions.device)
            
        # Calculate differences between consecutive predictions
        diffs = torch.diff(predictions, dim=1)
        
        # Encourage smooth transitions
        smoothness_loss = torch.mean(diffs ** 2)
        
        return self.lambda_temporal * smoothness_loss


class CombinedLoss(nn.Module):
    """
    Combined loss function using multiple objectives.
    
    Combines:
    - Classification loss (Focal or Weighted CE)
    - Temporal consistency loss
    - Optional regularization
    """
    
    def __init__(
        self,
        classification_loss: str = 'focal',
        use_temporal: bool = True,
        lambda_temporal: float = 0.1,
        l1_weight: float = 0.0001,
        l2_weight: float = 0.0001
    ):
        """
        Initialize combined loss.
        
        Args:
            classification_loss: 'focal', 'weighted_ce', or 'ce'
            use_temporal: Whether to use temporal consistency loss
            lambda_temporal: Weight for temporal loss
            l1_weight: L1 regularization weight
            l2_weight: L2 regularization weight
        """
        super().__init__()
        
        # Classification loss
        if classification_loss == 'focal':
            self.cls_loss = FocalLoss(alpha=0.25, gamma=2.0)
        elif classification_loss == 'weighted_ce':
            self.cls_loss = DrowsinessWeightedLoss()
        else:
            self.cls_loss = nn.CrossEntropyLoss()
            
        # Temporal loss
        self.use_temporal = use_temporal
        if use_temporal:
            self.temporal_loss = TemporalConsistencyLoss(lambda_temporal)
            
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        model: Optional[nn.Module] = None
    ) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            predictions: Model logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
            model: Model for regularization (optional)
            
        Returns:
            Combined loss value
        """
        # Classification loss
        loss = self.cls_loss(predictions, targets)
        
        # Temporal loss (if using sequence predictions)
        if self.use_temporal and len(predictions.shape) == 3:
            loss = loss + self.temporal_loss(predictions)
            
        # Regularization
        if model is not None and (self.l1_weight > 0 or self.l2_weight > 0):
            l1_loss = sum(torch.abs(p).sum() for p in model.parameters())
            l2_loss = sum(torch.pow(p, 2).sum() for p in model.parameters())
            
            reg_loss = self.l1_weight * l1_loss + self.l2_weight * l2_loss
            loss = loss + reg_loss
            
        return loss


class BalancedWeightedLoss(nn.Module):
    """
    Balanced weighted loss that adapts to class distribution.
    """
    
    def __init__(self):
        """Initialize balanced loss."""
        super().__init__()
        
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        class_counts: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute balanced loss.
        
        Args:
            inputs: Logits (batch_size, num_classes)
            targets: Ground truth labels
            class_counts: Number of samples per class (for weight calculation)
            
        Returns:
            Balanced loss
        """
        num_classes = inputs.shape[1]
        
        if class_counts is None:
            # Calculate from targets
            class_counts = torch.bincount(targets, minlength=num_classes)
            
        # Calculate weights inversely proportional to class frequency
        total_samples = class_counts.sum().float()
        weights = total_samples / (num_classes * class_counts.float() + 1e-8)
        weights = weights / weights.sum() * num_classes  # Normalize
        
        # Move weights to device
        weights = weights.to(inputs.device)
        
        # Compute weighted CE loss
        loss = F.cross_entropy(inputs, targets, weight=weights)
        
        return loss


def create_loss_function(config: dict) -> nn.Module:
    """
    Factory function to create loss function from config.
    
    Args:
        config: Loss configuration dictionary
        
    Returns:
        Loss function instance
    """
    loss_type = config.get('type', 'combined')
    
    if loss_type == 'focal':
        return FocalLoss(
            alpha=config.get('alpha', 0.25),
            gamma=config.get('gamma', 2.0)
        )
    elif loss_type == 'weighted_ce':
        return DrowsinessWeightedLoss(class_weights=config.get('weights'))
    elif loss_type == 'combined':
        return CombinedLoss(
            classification_loss=config.get('classification', 'focal'),
            use_temporal=config.get('use_temporal', True),
            lambda_temporal=config.get('lambda_temporal', 0.1)
        )
    else:
        return nn.CrossEntropyLoss()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test losses
    batch_size, num_classes = 32, 3
    inputs = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    print("Testing Loss Functions:")
    print(f"Input shape: {inputs.shape}, Target shape: {targets.shape}")
    
    focal_loss = FocalLoss()
    print(f"Focal Loss: {focal_loss(inputs, targets):.4f}")
    
    weighted_loss = DrowsinessWeightedLoss()
    print(f"Weighted Loss: {weighted_loss(inputs, targets):.4f}")
    
    combined_loss = CombinedLoss()
    print(f"Combined Loss: {combined_loss(inputs, targets):.4f}")
