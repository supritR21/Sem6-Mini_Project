"""
Camera Stream Module
Real-time video capture and frame processing.
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from queue import Queue
import threading
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CameraStream:
    """Real-time camera stream handler."""
    
    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        buffer_size: int = 30
    ):
        """
        Initialize camera stream.
        
        Args:
            camera_id: Camera device ID (0 = default camera)
            width: Frame width
            height: Frame height
            fps: Target FPS
            buffer_size: Frame buffer size
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.buffer_size = buffer_size
        
        self.cap = None
        self.frame_queue = Queue(maxsize=buffer_size)
        self.is_running = False
        self.frame_count = 0
        self.dropped_frames = 0
        
        logger.info(f"Initialized CameraStream (camera_id={camera_id}, "
                   f"resolution={width}x{height}, fps={fps})")
        
    def start(self) -> bool:
        """Start camera stream."""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                return False
                
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # Start capture thread
            self.is_running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            logger.info("Camera stream started")
            return True
            
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
            
    def _capture_loop(self) -> None:
        """Continuous capture loop."""
        while self.is_running:
            ret, frame = self.cap.read()
            
            if not ret:
                logger.warning("Failed to read frame from camera")
                break
                
            # Resize frame
            frame = cv2.resize(frame, (self.width, self.height))
            
            # Add to queue (drop if full)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                    self.dropped_frames += 1
                except:
                    pass
                    
            self.frame_queue.put(frame)
            self.frame_count += 1
            
    def get_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """
        Get frame from queue.
        
        Args:
            timeout: Wait timeout in seconds
            
        Returns:
            Frame or None if timeout
        """
        try:
            frame = self.frame_queue.get(timeout=timeout)
            return frame
        except:
            return None
            
    def get_frames_batch(self, batch_size: int) -> Optional[np.ndarray]:
        """
        Get batch of frames.
        
        Args:
            batch_size: Number of frames to get
            
        Returns:
            Frames array (batch_size, height, width, 3) or None
        """
        frames = []
        
        for _ in range(batch_size):
            frame = self.get_frame(timeout=0.1)
            if frame is not None:
                frames.append(frame)
                
        if len(frames) > 0:
            return np.array(frames)
        return None
        
    def stop(self) -> None:
        """Stop camera stream."""
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
            
        logger.info(f"Camera stream stopped. "
                   f"Frames captured: {self.frame_count}, "
                   f"Frames dropped: {self.dropped_frames}")
        
    def get_fps_actual(self) -> float:
        """Get actual FPS."""
        if self.frame_count > 0:
            return self.frame_count / max(1, self.capture_thread.ident)
        return 0
        
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class VideoFileStream:
    """Stream video from file."""
    
    def __init__(self, video_path: str):
        """
        Initialize video file stream.
        
        Args:
            video_path: Path to video file
        """
        self.video_path = Path(video_path)
        
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        self.cap = None
        self.frame_count = 0
        self.total_frames = 0
        self.fps = 30
        self.width = 640
        self.height = 480
        
        self._init_video()
        logger.info(f"Initialized VideoFileStream: {self.video_path}")
        
    def _init_video(self) -> None:
        """Initialize video file."""
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            raise IOError(f"Failed to open video: {self.video_path}")
            
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Video info: {self.width}x{self.height}, {self.fps}fps, "
                   f"{self.total_frames} frames")
        
    def get_frame(self) -> Optional[np.ndarray]:
        """Get next frame."""
        if self.cap is None:
            return None
            
        ret, frame = self.cap.read()
        
        if ret:
            self.frame_count += 1
        else:
            logger.info(f"Reached end of video ({self.frame_count} frames)")
            
        return frame if ret else None
        
    def set_frame(self, frame_idx: int) -> bool:
        """Set current frame."""
        if self.cap is None:
            return False
            
        return self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        
    def get_progress(self) -> float:
        """Get playback progress (0-1)."""
        if self.total_frames > 0:
            return self.frame_count / self.total_frames
        return 0
        
    def close(self) -> None:
        """Close video file."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            
    def __enter__(self):
        """Context manager."""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def apply_preprocessing(frame: np.ndarray) -> np.ndarray:
    """
    Preprocess frame for face detection.
    
    Args:
        frame: Input frame (BGR)
        
    Returns:
        Preprocessed frame (RGB)
    """
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Optional: Histogram equalization for better face detection
    frame_rgb_yuv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YCrCb)
    frame_rgb_yuv[:, :, 0] = cv2.equalizeHist(frame_rgb_yuv[:, :, 0])
    frame_rgb = cv2.cvtColor(frame_rgb_yuv, cv2.COLOR_YCrCb2RGB)
    
    # Normalize
    frame_normalized = frame_rgb.astype(np.float32) / 255.0
    
    return frame_normalized


def apply_postprocessing(frame: np.ndarray) -> np.ndarray:
    """Apply postprocessing for display."""
    # Denormalize
    frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
    
    # RGB to BGR for OpenCV
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    return frame_bgr


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Camera Stream Module")
