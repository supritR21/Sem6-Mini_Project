"""
Main Entry Point
Real-time drowsiness detection system demonstration.
"""

import argparse
import numpy as np
import torch
import yaml
from pathlib import Path
import logging

from src.data import FacialLandmarkFeatureExtractor
from src.inference import CameraStream, RealtimePredictor, MultiLevelAlertSystem
from src.models import create_model
from src.utils import setup_logger


logger = logging.getLogger(__name__)


class DrowsinessDetectionSystem:
    """Complete drowsiness detection system."""
    
    def __init__(
        self,
        model_path: str,
        config_path: str = 'configs/model_config.yaml',
        alert_config_path: str = 'configs/alert_config.yaml',
        device: str = 'cuda'
    ):
        """
        Initialize system.
        
        Args:
            model_path: Path to trained model
            config_path: Path to model config
            alert_config_path: Path to alert config
            device: Device to use
        """
        self.device = device
        
        # Load configs
        with open(config_path, 'r') as f:
            self.model_config = yaml.safe_load(f)
        
        with open(alert_config_path, 'r') as f:
            self.alert_config = yaml.safe_load(f)
        
        # Load model
        logger.info(f"Loading model from {model_path}")
        self.model = create_model(self.model_config.get('model', {}))
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        # Initialize components
        self.feature_extractor = FacialLandmarkFeatureExtractor()
        self.predictor = RealtimePredictor(self.model, self.model_config.get('model', {}), device)
        self.alert_system = MultiLevelAlertSystem(self.alert_config)
        
        # Try to import MediaPipe
        try:
            import mediapipe as mp
            self.mp_face = mp.solutions.face_mesh
            self.face_mesh = self.mp_face.FaceMesh()
            self.has_mediapipe = True
        except ImportError:
            logger.warning("MediaPipe not installed. Use extract_features manually.")
            self.has_mediapipe = False
        
        logger.info("System initialized successfully")
        
    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process single frame.
        
        Args:
            frame: Input frame (H, W, 3)
            
        Returns:
            Processing results with alert info
        """
        if not self.has_mediapipe:
            logger.warning("MediaPipe required for frame processing")
            return None
        
        # Detect face landmarks
        results = self.face_mesh.process(frame)
        
        if not results.multi_face_landmarks:
            logger.debug("No face detected in frame")
            return None
        
        # Get first face
        landmarks = results.multi_face_landmarks[0]
        landmarks_np = np.array([(lm.x, lm.y, lm.z) for lm in landmarks.landmark])
        
        # Extract features
        ear_left = self.feature_extractor.extract_eye_aspect_ratio(landmarks_np, 'left')
        ear_right = self.feature_extractor.extract_eye_aspect_ratio(landmarks_np, 'right')
        mar = self.feature_extractor.extract_mouth_aspect_ratio(landmarks_np)
        pitch, yaw, roll = self.feature_extractor.extract_head_pose(landmarks_np)
        
        # Aggregate features
        feature_vector = np.array([
            ear_left, ear_right, mar,
            pitch, yaw, roll,
            0.0,  # blink_rate (need time series)
            0.0,  # yawn_duration (need time series)
            0.0,  # perclos (need time series)
            0.0   # gaze_deviation (need time series)
        ], dtype=np.float32)
        
        # Predict
        prediction = self.predictor.predict(feature_vector)
        
        if prediction is None:
            return None
        
        # Alert processing
        fatigue_score = prediction['smoothed_fatigue_score']
        alert = self.alert_system.process(fatigue_score, {
            'ear_left': ear_left,
            'ear_right': ear_right,
            'mar': mar,
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll
        })
        
        result = {
            'prediction': prediction,
            'alert': alert,
            'status': self.alert_system.get_status()
        }
        
        return result
    
    def run_realtime(self, camera_id: int = 0):
        """
        Run real-time detection from camera.
        
        Args:
            camera_id: Camera device ID
        """
        logger.info("Starting real-time detection...")
        
        with CameraStream(camera_id=camera_id) as stream:
            frame_count = 0
            
            try:
                while True:
                    frame = stream.get_frame()
                    if frame is None:
                        continue
                    
                    # Process frame
                    result = self.process_frame(frame)
                    
                    if result:
                        logger.info(f"Frame {frame_count}: "
                                   f"Alert={result['status']['alert_level']}, "
                                   f"Score={result['status']['fatigue_score']:.1f}")
                        
                        if result['alert']:
                            logger.warning(f"ALERT: {result['alert']['alert_level']}")
                    
                    frame_count += 1
                    
            except KeyboardInterrupt:
                logger.info(f"Detection stopped. Processed {frame_count} frames")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Drowsiness Detection System')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pt',
                       help='Path to trained model')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                       help='Model config path')
    parser.add_argument('--alert-config', type=str, default='configs/alert_config.yaml',
                       help='Alert config path')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger('main', log_dir='./logs')
    logger.info("="*50)
    logger.info("DROWSINESS DETECTION SYSTEM - REALTIME MODE")
    logger.info("="*50)
    
    # Initialize system
    system = DrowsinessDetectionSystem(
        model_path=args.model,
        config_path=args.config,
        alert_config_path=args.alert_config,
        device=args.device
    )
    
    # Run
    system.run_realtime(camera_id=args.camera)


if __name__ == "__main__":
    main()
