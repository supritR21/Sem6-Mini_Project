"""
Feature Engineering Module
Extract behavioral and geometric features from facial landmarks.
"""

import numpy as np
import logging
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FacialFeatures:
    """Container for extracted facial features."""
    eye_aspect_ratio_left: float
    eye_aspect_ratio_right: float
    mouth_aspect_ratio: float
    head_pitch: float  # Forward/backward tilt
    head_yaw: float  # Left/right rotation
    head_roll: float  # Side tilt
    blink_rate: float
    yawn_duration: float
    perclos: float  # Percentage of eyelid closure
    gaze_deviation: float
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array."""
        return np.array([
            self.eye_aspect_ratio_left,
            self.eye_aspect_ratio_right,
            self.mouth_aspect_ratio,
            self.head_pitch,
            self.head_yaw,
            self.head_roll,
            self.blink_rate,
            self.yawn_duration,
            self.perclos,
            self.gaze_deviation
        ])


class FacialLandmarkFeatureExtractor:
    """Extract features from MediaPipe facial landmarks."""
    
    # Eye landmark indices (MediaPipe Face Mesh)
    LEFT_EYE = [362, 385, 386, 387, 388, 390, 391, 393, 398, 466, 477, 478, 479, 480, 481, 482]
    RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 156, 157, 158, 159, 160, 161, 246, 247]
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]
    
    # Mouth landmark indices
    MOUTH_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    MOUTH_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    
    # Head pose estimation landmarks
    HEAD_LANDMARKS = [1, 33, 61, 199, 263, 291]
    
    def __init__(self):
        """Initialize feature extractor."""
        logger.info("Initialized FacialLandmarkFeatureExtractor")
        self.prev_eye_closed = False
        self.blink_count = 0
        self.yawn_start_time = None
        
    def extract_eye_aspect_ratio(
        self,
        landmarks: np.ndarray,
        eye_type: str = 'left'
    ) -> float:
        """
        Calculate Eye Aspect Ratio (EAR).
        
        EAR = ||p2 - p6|| + ||p3 - p5|| / (2 * ||p1 - p4||)
        
        Lower EAR = eyes more closed
        Threshold typically: EAR < 0.2 indicates closed eyes
        
        Args:
            landmarks: Shape (468, 3) - MediaPipe face landmarks
            eye_type: 'left' or 'right'
            
        Returns:
            Eye Aspect Ratio (float)
        """
        eye_indices = self.LEFT_EYE if eye_type == 'left' else self.RIGHT_EYE
        
        # Get eye landmark coordinates
        eye_landmarks = landmarks[eye_indices, :2]  # (x, y)
        
        # Calculate eye height (p2-p6 and p3-p5)
        height_1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        height_2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Calculate eye width (p1-p4)
        width = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        # EAR calculation
        ear = (height_1 + height_2) / (2 * width + 1e-6)
        
        return float(ear)
        
    def extract_mouth_aspect_ratio(self, landmarks: np.ndarray) -> float:
        """
        Calculate Mouth Aspect Ratio (MAR).
        
        MAR = ||p3 - p9|| + ||p2 - p10|| + ||p4 - p8|| / (3 * ||p1 - p7||)
        
        Higher MAR = mouth more open (yawning/talking)
        Threshold typically: MAR > 0.5 indicates open mouth
        
        Args:
            landmarks: Shape (468, 3)
            
        Returns:
            Mouth Aspect Ratio (float)
        """
        # Simplified mouth access using key points
        mouth_landmarks = landmarks[self.MOUTH_INNER, :2]
        
        if len(mouth_landmarks) < 12:
            return 0.0
            
        # Pseudo-landmarks for MAR calculation
        p1 = mouth_landmarks[0]  # Top-left
        p7 = mouth_landmarks[len(mouth_landmarks)//2]  # Bottom
        
        # Calculate heights
        heights = []
        for i in range(0, len(mouth_landmarks)//2, 2):
            if i+1 < len(mouth_landmarks):
                h = np.linalg.norm(mouth_landmarks[i] - mouth_landmarks[i+1])
                heights.append(h)
                
        avg_height = np.mean(heights) if heights else 0
        width = np.linalg.norm(p1 - p7)
        
        mar = (avg_height / (width + 1e-6)) if width > 0 else 0
        
        return float(mar)
        
    def extract_head_pose(self, landmarks: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate head pose (Pitch, Yaw, Roll) from landmarks.
        
        Uses 6 key facial landmarks:
        - Nose tip
        - Chin
        - Left and right eye corners
        - Left and right mouth corners
        
        Returns:
            (pitch, yaw, roll) in degrees
        """
        try:
            import cv2
            
            # Image plane size (arbitrary)
            image_size = (480, 640)
            
            # 3D model points (reference head model)
            model_points = np.array([
                (0.0, 0.0, 0.0),      # Nose tip
                (0.0, -330.0, -65.0), # Chin
                (-225.0, 170.0, -135.0),  # Left eye
                (225.0, 170.0, -135.0),   # Right eye
                (-150.0, -150.0, -125.0), # Left mouth
                (150.0, -150.0, -125.0),  # Right mouth
            ])
            
            # Get 2D image points from landmarks
            landmarks_2d = landmarks[:, :2]
            
            # Key facial points
            image_points = np.array([
                landmarks_2d[1],      # Nose (landmark 1)
                landmarks_2d[152],    # Chin (landmark 152)
                landmarks_2d[263],    # Left eye (landmark 263)
                landmarks_2d[33],     # Right eye (landmark 33)
                landmarks_2d[287],    # Left mouth (landmark 287)
                landmarks_2d[57],     # Right mouth (landmark 57)
            ], dtype=np.float32)
            
            # Camera matrix (assuming 640x480 image)
            focal_length = image_size[1]
            center = (image_size[1] / 2, image_size[0] / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float32)
            
            dist_coeffs = np.zeros((4, 1))
            
            # Solve PnP
            success, rotation_vec, translation_vec = cv2.solvePnP(
                model_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                useExtrinsicGuess=False,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # Convert rotation vector to rotation matrix
                rotation_mat, _ = cv2.Rodrigues(rotation_vec)
                
                # Extract pitch, yaw, roll (Euler angles)
                pitch = np.arctan2(rotation_mat[2, 1], rotation_mat[2, 2]) * 180 / np.pi
                yaw = np.arcsin(-rotation_mat[2, 0]) * 180 / np.pi
                roll = np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0]) * 180 / np.pi
                
                return float(pitch), float(yaw), float(roll)
                
        except ImportError:
            logger.warning("OpenCV not available for head pose estimation")
            
        return 0.0, 0.0, 0.0
        
    def calculate_perclos(
        self,
        eye_aspect_ratios: np.ndarray,
        window_size: int = 60,
        ear_threshold: float = 0.2
    ) -> float:
        """
        Calculate PERCLOS (Percentage of Eyelid Closure).
        
        PERCLOS = (number of frames with EAR < threshold) / total frames * 100
        
        PERCLOS > 70% for 1 min = drowsiness indicator
        
        Args:
            eye_aspect_ratios: Array of EAR values over time
            window_size: Number of frames to consider
            ear_threshold: Threshold for eye closure
            
        Returns:
            PERCLOS percentage (0-100)
        """
        if len(eye_aspect_ratios) < window_size:
            window_size = len(eye_aspect_ratios)
            
        recent_ears = eye_aspect_ratios[-window_size:]
        closed_frames = np.sum(recent_ears < ear_threshold)
        perclos = (closed_frames / window_size) * 100
        
        return float(perclos)
        
    def calculate_blink_rate(
        self,
        eye_aspect_ratios: np.ndarray,
        fps: float = 30,
        ear_threshold: float = 0.2,
        window_seconds: float = 60
    ) -> float:
        """
        Calculate blink rate (blinks per minute).
        
        Args:
            eye_aspect_ratios: Time series of EAR values
            fps: Frames per second
            ear_threshold: Threshold for detecting blink
            window_seconds: Time window for calculation
            
        Returns:
            Blinks per minute
        """
        window_frames = int(fps * window_seconds)
        if len(eye_aspect_ratios) < window_frames:
            window_frames = len(eye_aspect_ratios)
            
        recent_ears = eye_aspect_ratios[-window_frames:]
        
        # Detect blink transitions (open -> closed -> open)
        closed = recent_ears < ear_threshold
        transitions = np.diff(closed.astype(int))
        blinks = np.sum(transitions == -1)  # Closing transitions
        
        # Calculate blinks per minute
        actual_duration_minutes = window_frames / fps / 60
        blink_rate = blinks / actual_duration_minutes if actual_duration_minutes > 0 else 0
        
        return float(blink_rate)
        
    def estimate_gaze_deviation(
        self,
        landmarks: np.ndarray,
        iris_center_left: Optional[np.ndarray] = None,
        iris_center_right: Optional[np.ndarray] = None
    ) -> float:
        """
        Estimate gaze deviation from forward-looking position.
        
        Args:
            landmarks: Face landmarks
            iris_center_left: Iris center for left eye
            iris_center_right: Iris center for right eye
            
        Returns:
            Gaze deviation angle (degrees)
        """
        # Use iris landmarks to estimate gaze
        left_iris = landmarks[self.LEFT_IRIS, :2]
        right_iris = landmarks[self.RIGHT_IRIS, :2]
        
        if len(left_iris) == 0 or len(right_iris) == 0:
            return 0.0
            
        left_iris_center = np.mean(left_iris, axis=0)
        right_iris_center = np.mean(right_iris, axis=0)
        
        # Calculate gaze angle
        gaze_vector = right_iris_center - left_iris_center
        gaze_angle = np.arctan2(gaze_vector[1], gaze_vector[0]) * 180 / np.pi
        
        return float(gaze_angle)


class FeatureAggregator:
    """Aggregate features over time windows."""
    
    @staticmethod
    def aggregate_blink_metrics(
        ear_values: np.ndarray,
        fps: float = 30,
        window_size: int = 30
    ) -> Dict[str, float]:
        """
        Aggregate blink-related metrics.
        
        Returns:
            Dictionary with blink statistics
        """
        if len(ear_values) < window_size:
            window_size = len(ear_values)
            
        recent = ear_values[-window_size:]
        
        return {
            'mean_ear': float(np.mean(recent)),
            'std_ear': float(np.std(recent)),
            'min_ear': float(np.min(recent)),
            'max_ear': float(np.max(recent)),
            'perclos': float(np.sum(recent < 0.2) / len(recent) * 100)
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Feature Engineering Module")
