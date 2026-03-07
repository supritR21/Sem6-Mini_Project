"""
Alert Engine Module
Multi-level intelligent alert system with hysteresis and contextual awareness.
"""

import numpy as np
import warnings
from typing import Dict, Optional, List
from datetime import datetime
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class AlertEvent:
    """Alert event container."""
    timestamp: datetime
    alert_level: str
    fatigue_score: float
    duration_seconds: float
    features: Dict


class AlertEngine:
    """
    Multi-level alert system with intelligent thresholds.
    
    Levels:
    - Safe (0-30): No alert
    - Soft Alert (30-50): Gentle beep
    - Warning (50-75): Escalating alarm
    - Danger (75-100): Urgent alarm
    """
    
    ALERT_LEVELS = {
        'safe': (0, 30),
        'soft_alert': (30, 50),
        'warning': (50, 75),
        'danger': (75, 100)
    }
    
    def __init__(self, config: Dict):
        """
        Initialize alert engine.
        
        Args:
            config: Alert configuration dictionary
        """
        self.config = config
        self.alert_config = config.get('alert_system', {})
        
        # Hysteresis settings
        self.hysteresis_enabled = config.get('alert_triggering', {}).get('hysteresis', {}).get('enabled', True)
        self.upper_threshold = config.get('alert_triggering', {}).get('hysteresis', {}).get('upper_threshold_increase', 5)
        self.lower_threshold = config.get('alert_triggering', {}).get('hysteresis', {}).get('lower_threshold_decrease', 10)
        
        # Current state
        self.current_level = 'safe'
        self.current_score = 0.0
        self.level_start_time = datetime.now()
        self.alert_history: List[AlertEvent] = []
        
        # Trend analysis
        self.score_history = []
        self.max_history_len = 100
        
        logger.info("Initialized AlertEngine")
        
    def update(self, fatigue_score: float, features: Dict) -> Optional[Dict]:
        """
        Update alert status based on fatigue score.
        
        Args:
            fatigue_score: Current fatigue score (0-100)
            features: Current feature dict
            
        Returns:
            Alert event if triggered, None otherwise
        """
        self.current_score = fatigue_score
        self.score_history.append(fatigue_score)
        
        if len(self.score_history) > self.max_history_len:
            self.score_history.pop(0)
            
        # Determine alert level
        new_level = self._get_alert_level(fatigue_score)
        
        # Apply hysteresis if enabled
        if self.hysteresis_enabled:
            if new_level != self.current_level:
                # Check hysteresis conditions
                if not self._check_hysteresis(new_level, fatigue_score):
                    return None
                    
        # Check temporal validation
        temporal_config = self.config.get('alert_triggering', {}).get('temporal_validation', {})
        if temporal_config.get('enabled', True):
            # Simple version - in production, track consecutive frames
            pass
            
        # Level changed
        if new_level != self.current_level:
            duration = (datetime.now() - self.level_start_time).total_seconds()
            
            # Create alert event
            alert_event = AlertEvent(
                timestamp=datetime.now(),
                alert_level=new_level,
                fatigue_score=fatigue_score,
                duration_seconds=duration,
                features=features
            )
            
            self.alert_history.append(alert_event)
            self.current_level = new_level
            self.level_start_time = datetime.now()
            
            logger.info(f"Alert level changed: {self.current_level} (score: {fatigue_score:.1f})")
            
            return {
                'alert_level': new_level,
                'fatigue_score': fatigue_score,
                'timestamp': datetime.now().isoformat(),
                'actions': self._get_alert_actions(new_level)
            }
            
        return None
        
    def _get_alert_level(self, score: float) -> str:
        """Determine alert level from score."""
        for level, (low, high) in self.ALERT_LEVELS.items():
            if low <= score < high:
                return level
        return 'danger'
        
    def _check_hysteresis(self, new_level: str, score: float) -> bool:
        """Apply hysteresis to prevent toggle."""
        if new_level == 'danger':
            # Always alert on danger
            return True
        elif new_level == 'warning':
            # From lower level, need extra score
            if self.current_level in ['safe', 'soft_alert']:
                threshold = self.ALERT_LEVELS['warning'][0] + self.upper_threshold
                return score >= threshold
            return True
        elif new_level == 'soft_alert':
            if self.current_level == 'safe':
                threshold = self.ALERT_LEVELS['soft_alert'][0] + self.upper_threshold
                return score >= threshold
            # Harder to go back to safe
            elif self.current_level in ['warning', 'danger']:
                threshold = self.ALERT_LEVELS['soft_alert'][1] - self.lower_threshold
                return score <= threshold
            return True
        elif new_level == 'safe':
            # Hard to go back to safe from higher levels
            if self.current_level in ['warning', 'danger', 'soft_alert']:
                threshold = self.ALERT_LEVELS['soft_alert'][0] - self.lower_threshold
                return score <= threshold
            return True
            
        return True
        
    def _get_alert_actions(self, alert_level: str) -> List[str]:
        """Get actions for alert level."""
        actions = {
            'safe': [],
            'soft_alert': ['play_audio', 'display_message'],
            'warning': ['play_audio', 'display_message', 'haptic_feedback'],
            'danger': ['play_audio', 'display_message', 'haptic_feedback', 'log_critical']
        }
        return actions.get(alert_level, [])
        
    def get_trend_slope(self, window: int = 10) -> float:
        """
        Calculate trend slope.
        
        Returns:
            Slope of fatigue score trend
        """
        if len(self.score_history) < window:
            return 0.0
            
        recent_scores = np.array(self.score_history[-window:])
        x = np.arange(len(recent_scores))
        
        # Simple linear regression
        z = np.polyfit(x, recent_scores, 1)
        slope = z[0]
        
        return float(slope)
        
    def get_statistics(self) -> Dict:
        """Get alert statistics."""
        if len(self.score_history) == 0:
            return {}
            
        scores = np.array(self.score_history)
        
        return {
            'mean_score': float(np.mean(scores)),
            'max_score': float(np.max(scores)),
            'min_score': float(np.min(scores)),
            'std_score': float(np.std(scores)),
            'trend_slope': self.get_trend_slope(),
            'current_level': self.current_level,
            'total_alerts': len(self.alert_history)
        }


class YawnDetectionHandler:
    """Handle yawn detection and suppression."""
    
    def __init__(self, config: Dict):
        """Initialize yawn handler."""
        self.config = config
        self.yawn_config = config.get('advanced_features', {}).get('yawn_handling', {})
        self.suppress_alerts = self.yawn_config.get('suppress_alert_during_yawn', False)
        self.suppression_duration = self.yawn_config.get('yawn_suppression_duration_seconds', 5)
        
        self.yawn_detected_time = None
        self.is_suppressed = False
        
    def detect_yawn(self, mouth_aspect_ratio: float) -> bool:
        """
        Detect yawn event.
        
        Args:
            mouth_aspect_ratio: MAR value
            
        Returns:
            True if yawn detected
        """
        mar_threshold = self.yawn_config.get('normal_yawn_indicators', {}).get('mouth_open_threshold', 0.6)
        
        if mouth_aspect_ratio > mar_threshold:
            if self.yawn_detected_time is None:
                self.yawn_detected_time = datetime.now()
                return True
            return False
        else:
            self.yawn_detected_time = None
            return False
            
    def should_suppress_alert(self) -> bool:
        """Check if alert should be suppressed."""
        if not self.suppress_alerts or self.yawn_detected_time is None:
            return False
            
        elapsed = (datetime.now() - self.yawn_detected_time).total_seconds()
        
        if elapsed < self.suppression_duration:
            return True
        else:
            self.yawn_detected_time = None
            return False


class MultiLevelAlertSystem:
    """Complete multi-level alert system."""
    
    def __init__(self, config: Dict):
        """Initialize complete alert system."""
        self.config = config
        self.alert_engine = AlertEngine(config)
        self.yawn_handler = YawnDetectionHandler(config)
        
    def process(
        self,
        fatigue_score: float,
        features: Dict
    ) -> Optional[Dict]:
        """
        Process alert logic.
        
        Args:
            fatigue_score: Current fatigue score
            features: Current features dict
            
        Returns:
            Alert action dict or None
        """
        # Check yawn suppression
        if self.yawn_handler.should_suppress_alert():
            logger.debug("Alert suppressed due to yawn")
            return None
            
        # Update alert engine
        alert = self.alert_engine.update(fatigue_score, features)
        
        return alert
        
    def get_status(self) -> Dict:
        """Get complete system status."""
        return {
            'alert_level': self.alert_engine.current_level,
            'fatigue_score': self.alert_engine.current_score,
            'statistics': self.alert_engine.get_statistics(),
            'yawn_suppressed': self.yawn_handler.is_suppressed
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Alert Engine Module")
