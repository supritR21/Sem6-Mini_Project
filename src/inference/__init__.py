"""
Inference module initialization.
"""

from .camera_stream import CameraStream, VideoFileStream
from .predictor import RealtimePredictor, BatchPredictor, EnsemblePredictor, create_predictor, SlidingWindowBuffer
from .alert_engine import AlertEngine, MultiLevelAlertSystem, YawnDetectionHandler

__all__ = [
    'CameraStream',
    'VideoFileStream',
    'RealtimePredictor',
    'BatchPredictor',
    'EnsemblePredictor',
    'create_predictor',
    'SlidingWindowBuffer',
    'AlertEngine',
    'MultiLevelAlertSystem',
    'YawnDetectionHandler'
]
