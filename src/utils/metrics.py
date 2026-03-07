"""
Metrics Module
Evaluation metrics for model assessment.
"""

import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    classification_report
)
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate evaluation metrics."""
    
    @staticmethod
    def calculate_all(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray = None
    ) -> Dict:
        """
        Calculate all evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (for ROC-AUC)
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        
        # Per-class metrics
        metrics['precision'] = float(precision_score(y_true, y_pred, average='weighted', zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
        metrics['f1'] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Per-class metrics
        for i in range(3):
            mask = (y_true == i)
            if np.any(mask):
                class_acc = np.sum((y_pred[mask] == i)) / np.sum(mask)
                metrics[f'class_{i}_recall'] = float(class_acc)
        
        # ROC-AUC (if probabilities provided)
        if y_proba is not None:
            try:
                # One-vs-rest ROC-AUC
                roc_auc = roc_auc_score(
                    y_true,
                    y_proba,
                    multi_class='ovr',
                    average='weighted'
                )
                metrics['roc_auc'] = float(roc_auc)
            except:
                logger.warning("Could not calculate ROC-AUC")
        
        # Specificity and sensitivity
        metrics['specificity'] = MetricsCalculator.calculate_specificity(y_true, y_pred)
        metrics['sensitivity'] = float(recall_score(y_true, y_pred, average='weighted', zero_division=0))
        
        return metrics
        
    @staticmethod
    def calculate_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate specificity (True Negative Rate).
        
        For multi-class: macro average specificity
        """
        specificities = []
        num_classes = int(np.max(y_true)) + 1
        
        for i in range(num_classes):
            # True negatives: not class i and predicted as not i
            tn = np.sum((y_true != i) & (y_pred != i))
            # False positives: not class i but predicted as i
            fp = np.sum((y_true != i) & (y_pred == i))
            
            if (tn + fp) > 0:
                spec = tn / (tn + fp)
                specificities.append(spec)
        
        return float(np.mean(specificities)) if specificities else 0.0
        
    @staticmethod
    def calculate_detection_latency(
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        threshold: int = 1  # Class 1 = drowsy
    ) -> float:
        """
        Calculate Mean Time To Detect (MTTD).
        
        Measures how quickly system detects drowsiness.
        
        Args:
            predictions: Time series predictions
            ground_truth: Time series ground truth
            threshold: Class to detect
            
        Returns:
            Mean frames until detection
        """
        detection_times = []
        
        for i in range(len(ground_truth)):
            if ground_truth[i] >= threshold:
                # Look back to find when detection started
                for j in range(i, -1, -1):
                    if predictions[j] >= threshold:
                        detection_time = i - j
                        detection_times.append(detection_time)
                        break
        
        return float(np.mean(detection_times)) if detection_times else float('inf')
        
    @staticmethod
    def calculate_false_alarm_rate(
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ) -> float:
        """
        Calculate False Alarm Rate (False Positive Rate).
        
        Args:
            predictions: Predicted labels
            ground_truth: Ground truth labels
            
        Returns:
            False alarm rate (0-1)
        """
        # False positives: predicted drowsy but actually alert
        fp = np.sum((predictions >= 1) & (ground_truth == 0))
        # Total negatives (alert samples)
        total_negatives = np.sum(ground_truth == 0)
        
        if total_negatives > 0:
            return float(fp / total_negatives)
        return 0.0
        
    @staticmethod
    def calculate_missed_detection_rate(
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ) -> float:
        """
        Calculate Missed Detection Rate (False Negative Rate).
        
        Args:
            predictions: Predicted labels
            ground_truth: Ground truth labels
            
        Returns:
            Missed detection rate (0-1)
        """
        # False negatives: predicted alert but actually drowsy
        fn = np.sum((predictions == 0) & (ground_truth >= 1))
        # Total positives (drowsy samples)
        total_positives = np.sum(ground_truth >= 1)
        
        if total_positives > 0:
            return float(fn / total_positives)
        return 0.0


class MetricsTracker:
    """Track metrics over training."""
    
    def __init__(self):
        """Initialize tracker."""
        self.train_metrics = []
        self.val_metrics = []
        
    def add_train_metrics(self, epoch: int, metrics: Dict) -> None:
        """Add training metrics."""
        metrics['epoch'] = epoch
        self.train_metrics.append(metrics)
        
    def add_val_metrics(self, epoch: int, metrics: Dict) -> None:
        """Add validation metrics."""
        metrics['epoch'] = epoch
        self.val_metrics.append(metrics)
        
    def get_best_epoch(self, metric_name: str = 'f1', mode: str = 'max') -> Tuple[int, float]:
        """
        Get best epoch by metric.
        
        Args:
            metric_name: Metric to track
            mode: 'max' or 'min'
            
        Returns:
            (best_epoch, best_value)
        """
        if not self.val_metrics:
            return -1, 0.0
            
        values = [m[metric_name] for m in self.val_metrics if metric_name in m]
        
        if not values:
            return -1, 0.0
            
        if mode == 'max':
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)
            
        return self.val_metrics[best_idx]['epoch'], float(values[best_idx])
        
    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.val_metrics:
            return {}
            
        # Get final metrics
        final_metrics = self.val_metrics[-1]
        
        # Calculate improvements
        if len(self.val_metrics) > 1:
            initial_f1 = self.val_metrics[0].get('f1', 0)
            final_f1 = final_metrics.get('f1', 0)
            improvement = final_f1 - initial_f1
        else:
            improvement = 0
            
        return {
            'final_metrics': final_metrics,
            'f1_improvement': improvement,
            'total_epochs': len(self.val_metrics)
        }


def print_classification_report(y_true, y_pred, class_names=None):
    """Print classification report."""
    if class_names is None:
        class_names = ['Alert', 'Drowsy', 'Microsleep']
    
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_true, y_pred, target_names=class_names))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Metrics Module")
