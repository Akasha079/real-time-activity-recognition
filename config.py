"""
Configuration settings for the Real-Time Human Activity Recognition System.

Centralizes all configurable parameters including camera settings, model paths,
activity labels, and detection thresholds.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""

    # --- Camera Settings ---
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30

    # --- Model Settings ---
    MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    SKLEARN_MODEL_PATH = os.path.join(MODEL_DIR, "activity_rf_model.joblib")
    TENSORFLOW_MODEL_PATH = os.path.join(MODEL_DIR, "activity_nn_model.keras")
    SCALER_PATH = os.path.join(MODEL_DIR, "feature_scaler.joblib")
    LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")

    # --- Data Collection Settings ---
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    COLLECTED_DATA_PATH = os.path.join(DATA_DIR, "collected_poses.csv")
    COLLECTION_INTERVAL_MS = 100  # Milliseconds between samples during recording

    # --- Activity Labels ---
    ACTIVITY_LABELS = [
        "standing",
        "sitting",
        "walking",
        "waving",
        "jumping",
    ]

    # --- Detection Settings ---
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.6))
    MIN_DETECTION_CONFIDENCE = 0.5
    MIN_TRACKING_CONFIDENCE = 0.5

    # --- MediaPipe Pose Landmarks ---
    # Total landmarks: 33, each with x, y, z, visibility = 132 features
    NUM_LANDMARKS = 33
    FEATURES_PER_LANDMARK = 4  # x, y, z, visibility
    TOTAL_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK

    # --- Flask Settings ---
    SECRET_KEY = os.getenv("SECRET_KEY", "har-system-secret-key-change-in-production")
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT = int(os.getenv("FLASK_PORT", 5000))

    # --- Training Settings ---
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    RF_N_ESTIMATORS = 200
    RF_MAX_DEPTH = 20
    NN_EPOCHS = 50
    NN_BATCH_SIZE = 32

    @classmethod
    def ensure_directories(cls):
        """Create required directories if they do not exist."""
        os.makedirs(cls.MODEL_DIR, exist_ok=True)
        os.makedirs(cls.DATA_DIR, exist_ok=True)
