"""
Visualization Module
Plotting and visualization utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class MetricsVisualizer:
    """Visualize model metrics."""
    
    @staticmethod
    def plot_confusion_matrix(
        confusion_matrix: np.ndarray,
        class_names: List[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            confusion_matrix: Confusion matrix array
            class_names: List of class names
            save_path: Path to save figure
        """
        if class_names is None:
            class_names = ['Alert', 'Drowsy', 'Microsleep']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot heatmap
        im = ax.imshow(confusion_matrix, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)
        
        # Set ticks and labels
        ax.set(xticks=np.arange(confusion_matrix.shape[1]),
               yticks=np.arange(confusion_matrix.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               ylabel='True label',
               xlabel='Predicted label')
        
        # Rotate labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add text annotations
        for i in range(confusion_matrix.shape[0]):
            for j in range(confusion_matrix.shape[1]):
                ax.text(j, i, format(confusion_matrix[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if confusion_matrix[i, j] > confusion_matrix.max() / 2 else "black")
        
        fig.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()
            
    @staticmethod
    def plot_training_history(
        train_metrics: Dict,
        val_metrics: Dict,
        metric_name: str = 'f1',
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training history.
        
        Args:
            train_metrics: Training metrics per epoch
            val_metrics: Validation metrics per epoch
            metric_name: Metric to plot
            save_path: Path to save figure
        """
        epochs = range(1, len(train_metrics) + 1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_metrics.get(metric_name, []), 'b-', label='Train')
        plt.plot(epochs, val_metrics.get(metric_name, []), 'r-', label='Val')
        plt.xlabel('Epoch')
        plt.ylabel(metric_name.capitalize())
        plt.title(f'Training History: {metric_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training history to {save_path}")
        else:
            plt.show()
            
    @staticmethod
    def plot_roc_curve(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        class_idx: int = 1,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot ROC curve for binary classification.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            class_idx: Class index to plot
            save_path: Path to save figure
        """
        from sklearn.metrics import roc_curve, auc
        
        # Convert to binary
        y_binary = (y_true == class_idx).astype(int)
        
        fpr, tpr, thresholds = roc_curve(y_binary, y_proba[:, class_idx])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - Class {class_idx}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curve to {save_path}")
        else:
            plt.show()


class TemporalVisualizer:
    """Visualize temporal predictions."""
    
    @staticmethod
    def plot_predictions_timeline(
        predictions: np.ndarray,
        ground_truth: np.ndarray = None,
        fps: float = 30,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot predictions over time.
        
        Args:
            predictions: Predicted labels
            ground_truth: True labels
            fps: Frames per second for time axis
            save_path: Path to save figure
        """
        time_seconds = np.arange(len(predictions)) / fps
        
        plt.figure(figsize=(15, 6))
        
        # Plot predictions
        plt.plot(time_seconds, predictions, 'b-', label='Predictions', linewidth=1.5)
        
        # Plot ground truth if provided
        if ground_truth is not None:
            plt.plot(time_seconds, ground_truth, 'r--', label='Ground Truth', linewidth=1.5, alpha=0.7)
        
        plt.xlabel('Time (seconds)')
        plt.ylabel('Predicted Class')
        plt.title('Drowsiness Predictions Timeline')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yticks([0, 1, 2], ['Alert', 'Drowsy', 'Microsleep'])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved timeline to {save_path}")
        else:
            plt.show()
            
    @staticmethod
    def plot_fatigue_score(
        fatigue_scores: np.ndarray,
        alerts: List[Dict] = None,
        fps: float = 30,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot fatigue score over time.
        
        Args:
            fatigue_scores: Continuous fatigue scores (0-100)
            alerts: List of alert events
            fps: Frames per second
            save_path: Path to save figure
        """
        time_seconds = np.arange(len(fatigue_scores)) / fps
        
        plt.figure(figsize=(15, 6))
        
        # Plot fatigue score
        plt.plot(time_seconds, fatigue_scores, 'b-', linewidth=2, label='Fatigue Score')
        
        # Alert thresholds
        plt.axhline(y=30, color='yellow', linestyle='--', alpha=0.5, label='Soft Alert')
        plt.axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='Warning')
        plt.axhline(y=75, color='red', linestyle='--', alpha=0.5, label='Danger')
        
        # Mark alerts if provided
        if alerts:
            for alert in alerts:
                frame_idx = int(alert.get('frame_idx', 0))
                if frame_idx < len(time_seconds):
                    plt.scatter(time_seconds[frame_idx], fatigue_scores[frame_idx], 
                              color='red', s=100, marker='x', zorder=5)
        
        plt.xlabel('Time (seconds)')
        plt.ylabel('Fatigue Score (0-100)')
        plt.title('Fatigue Score Timeline')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 100])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved fatigue score plot to {save_path}")
        else:
            plt.show()


class FeatureVisualizer:
    """Visualize features."""
    
    @staticmethod
    def plot_feature_distributions(
        features: np.ndarray,
        feature_names: List[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot distributions of features.
        
        Args:
            features: Feature array (num_samples, num_features)
            feature_names: Names of features
            save_path: Path to save figure
        """
        num_features = features.shape[1]
        
        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(num_features)]
        
        fig, axes = plt.subplots(2, 5, figsize=(15, 8))
        axes = axes.flatten()
        
        for i in range(num_features):
            ax = axes[i]
            ax.hist(features[:, i], bins=50, edgecolor='black', alpha=0.7)
            ax.set_title(feature_names[i])
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved feature distributions to {save_path}")
        else:
            plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Visualization Module")
