"""
Video Stream Module.

Manages webcam capture and orchestrates the real-time processing pipeline:
frame acquisition, pose estimation, activity classification, and overlay rendering.
"""

import time
import logging
import threading
from collections import deque

import cv2
import numpy as np

from src.pose_estimator import PoseEstimator
from src.activity_classifier import ActivityClassifier

logger = logging.getLogger(__name__)


class VideoStream:
    """Captures and processes webcam video for activity recognition.

    Coordinates the full pipeline: webcam -> pose estimation -> classification,
    and renders visual overlays on each frame.

    Attributes:
        camera_index: Index of the video capture device.
        pose_estimator: MediaPipe-based pose landmark extractor.
        classifier: Trained activity prediction model.
        current_activity: Most recently detected activity label.
        current_confidence: Confidence of the current prediction.
        is_running: Whether the video stream is actively capturing.
    """

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
    ):
        """Initialize the video stream manager.

        Args:
            camera_index: OpenCV camera device index.
            frame_width: Desired capture width in pixels.
            frame_height: Desired capture height in pixels.
        """
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height

        self.pose_estimator = PoseEstimator()
        self.classifier = ActivityClassifier()

        self.cap: cv2.VideoCapture | None = None
        self.is_running = False

        self.current_activity = "No detection"
        self.current_confidence = 0.0
        self.current_features: np.ndarray | None = None

        # Activity history for smoothing predictions
        self._prediction_history: deque = deque(maxlen=10)
        self._lock = threading.Lock()

        # FPS tracking
        self._frame_count = 0
        self._fps_start_time = time.time()
        self._current_fps = 0.0

    def start(self) -> bool:
        """Open the webcam and begin capturing.

        Returns:
            True if the camera was opened successfully.
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

            if not self.cap.isOpened():
                logger.error("Failed to open camera at index %d", self.camera_index)
                return False

            self.is_running = True
            self._fps_start_time = time.time()
            self._frame_count = 0
            logger.info("Video stream started (camera index %d)", self.camera_index)
            return True

        except Exception as e:
            logger.error("Error starting video stream: %s", e)
            return False

    def stop(self):
        """Stop capturing and release the camera."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        logger.info("Video stream stopped.")

    def read_frame(self) -> np.ndarray | None:
        """Read a single raw frame from the webcam.

        Returns:
            BGR frame as numpy array, or None if capture failed.
        """
        if self.cap is None or not self.cap.isOpened():
            return None

        ret, frame = self.cap.read()
        if not ret:
            return None

        return frame

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Run the full processing pipeline on a single frame.

        Steps:
        1. Estimate pose landmarks.
        2. Extract feature vector.
        3. Classify activity (if model is loaded).
        4. Draw overlays.

        Args:
            frame: BGR image from the webcam.

        Returns:
            Annotated frame with pose landmarks and activity overlay.
        """
        # Pose estimation
        results = self.pose_estimator.estimate(frame)
        features = self.pose_estimator.extract_features(results)

        with self._lock:
            self.current_features = features

        # Draw pose landmarks
        frame = self.pose_estimator.draw_landmarks(frame, results)

        # Activity classification
        if features is not None and self.classifier.is_loaded:
            activity, confidence = self.classifier.predict(features)

            self._prediction_history.append((activity, confidence))
            smoothed = self._smooth_predictions()

            with self._lock:
                self.current_activity = smoothed[0]
                self.current_confidence = smoothed[1]
        elif features is None:
            with self._lock:
                self.current_activity = "No person detected"
                self.current_confidence = 0.0
        else:
            with self._lock:
                self.current_activity = "No model loaded"
                self.current_confidence = 0.0

        # Update FPS
        self._frame_count += 1
        elapsed = time.time() - self._fps_start_time
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start_time = time.time()

        # Draw overlays
        frame = self._draw_overlay(frame)

        return frame

    def _smooth_predictions(self) -> tuple[str, float]:
        """Smooth predictions using majority voting over recent frames.

        Returns:
            Tuple of (most_common_activity, average_confidence).
        """
        if not self._prediction_history:
            return "unknown", 0.0

        activities = [p[0] for p in self._prediction_history]
        confidences = [p[1] for p in self._prediction_history]

        # Majority vote
        from collections import Counter
        counter = Counter(activities)
        most_common = counter.most_common(1)[0][0]

        # Average confidence for the winning activity
        relevant_confidences = [
            c for a, c in self._prediction_history if a == most_common
        ]
        avg_confidence = sum(relevant_confidences) / len(relevant_confidences)

        return most_common, avg_confidence

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw activity label, confidence bar, and FPS on the frame.

        Args:
            frame: BGR image to annotate.

        Returns:
            Annotated frame.
        """
        h, w = frame.shape[:2]

        # Semi-transparent background for the top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Activity label
        with self._lock:
            activity = self.current_activity
            confidence = self.current_confidence

        label_text = f"Activity: {activity}"
        cv2.putText(
            frame, label_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 0), 2,
        )

        # Confidence bar
        if confidence > 0:
            conf_text = f"Confidence: {confidence:.1%}"
            cv2.putText(
                frame, conf_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1,
            )

            bar_width = int(200 * confidence)
            color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
            cv2.rectangle(frame, (250, 45), (250 + bar_width, 65), color, -1)
            cv2.rectangle(frame, (250, 45), (450, 65), (255, 255, 255), 1)

        # FPS counter
        fps_text = f"FPS: {self._current_fps:.1f}"
        cv2.putText(
            frame, fps_text,
            (w - 130, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 0), 1,
        )

        return frame

    def generate_frames(self):
        """Generator that yields JPEG-encoded frames for MJPEG streaming.

        Yields:
            Bytes of multipart MJPEG frame data suitable for Flask response.
        """
        while self.is_running:
            frame = self.read_frame()
            if frame is None:
                continue

            frame = self.process_frame(frame)

            ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    def get_status(self) -> dict:
        """Return the current stream and detection status.

        Returns:
            Dictionary with activity, confidence, FPS, and stream state.
        """
        with self._lock:
            return {
                "activity": self.current_activity,
                "confidence": self.current_confidence,
                "fps": round(self._current_fps, 1),
                "is_running": self.is_running,
                "model_loaded": self.classifier.is_loaded,
            }

    def __del__(self):
        """Release resources on garbage collection."""
        self.stop()
        self.pose_estimator.release()
