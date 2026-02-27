"""
Pose Estimator Module.

Uses MediaPipe Pose to extract body landmark coordinates from video frames.
Returns normalized feature vectors suitable for activity classification.
"""

import numpy as np
import mediapipe as mp


class PoseEstimator:
    """Extracts human pose landmarks from video frames using MediaPipe.

    Attributes:
        min_detection_confidence: Minimum confidence for initial pose detection.
        min_tracking_confidence: Minimum confidence for landmark tracking.
        pose: MediaPipe Pose instance.
        mp_drawing: MediaPipe drawing utilities for visualization.
        mp_pose: MediaPipe Pose solution reference.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize the pose estimator.

        Args:
            min_detection_confidence: Minimum confidence value [0.0, 1.0] for
                the pose detection to be considered successful.
            min_tracking_confidence: Minimum confidence value [0.0, 1.0] for
                the pose landmarks to be considered tracked successfully.
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def estimate(self, frame: np.ndarray):
        """Process a single frame and return MediaPipe pose results.

        Args:
            frame: BGR image as a numpy array (from OpenCV).

        Returns:
            MediaPipe pose results object, or None if processing fails.
        """
        import cv2

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.pose.process(rgb_frame)
        rgb_frame.flags.writeable = True
        return results

    def extract_features(self, results) -> np.ndarray | None:
        """Extract a flat feature vector from pose landmarks.

        Each of the 33 landmarks contributes 4 values: x, y, z, visibility.
        Total feature vector length: 33 * 4 = 132.

        Args:
            results: MediaPipe pose results from the estimate() method.

        Returns:
            Numpy array of shape (132,) with normalized landmark data,
            or None if no pose was detected.
        """
        if results is None or results.pose_landmarks is None:
            return None

        features = []
        for landmark in results.pose_landmarks.landmark:
            features.extend([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility,
            ])

        return np.array(features, dtype=np.float32)

    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """Draw pose landmarks and connections on the frame.

        Args:
            frame: BGR image as a numpy array.
            results: MediaPipe pose results.

        Returns:
            Frame with landmarks drawn on it.
        """
        if results is not None and results.pose_landmarks is not None:
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            )
        return frame

    def get_landmark_names(self) -> list[str]:
        """Return the names of all 33 pose landmarks.

        Returns:
            List of landmark name strings.
        """
        return [lm.name for lm in self.mp_pose.PoseLandmark]

    def get_feature_names(self) -> list[str]:
        """Return descriptive names for each feature in the feature vector.

        Returns:
            List of 132 feature name strings like 'NOSE_x', 'NOSE_y', etc.
        """
        names = []
        for lm_name in self.get_landmark_names():
            for suffix in ["x", "y", "z", "visibility"]:
                names.append(f"{lm_name}_{suffix}")
        return names

    def release(self):
        """Release MediaPipe resources."""
        self.pose.close()

    def __del__(self):
        """Cleanup on garbage collection."""
        try:
            self.release()
        except Exception:
            pass
