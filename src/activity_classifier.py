"""
Activity Classifier Module.

Loads a trained machine learning model and predicts human activities
from pose landmark feature vectors. Supports both scikit-learn and
TensorFlow/Keras models.
"""

import os
import logging
from typing import Optional

import numpy as np
import joblib

logger = logging.getLogger(__name__)


class ActivityClassifier:
    """Classifies human activities from pose feature vectors.

    Supports loading and inference with scikit-learn (Random Forest) and
    TensorFlow/Keras (neural network) models.

    Attributes:
        model: The loaded ML model (sklearn or keras).
        scaler: Feature scaler for input normalization.
        label_encoder: Encoder mapping numeric predictions to activity labels.
        model_type: Either 'sklearn' or 'tensorflow'.
        confidence_threshold: Minimum confidence to report a prediction.
        is_loaded: Whether a model has been successfully loaded.
    """

    def __init__(self, confidence_threshold: float = 0.6):
        """Initialize the classifier.

        Args:
            confidence_threshold: Minimum prediction confidence [0.0, 1.0]
                to consider a classification valid.
        """
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.model_type: Optional[str] = None
        self.confidence_threshold = confidence_threshold
        self.is_loaded = False

    def load_sklearn_model(
        self, model_path: str, scaler_path: str, label_encoder_path: str
    ) -> bool:
        """Load a scikit-learn model with its scaler and label encoder.

        Args:
            model_path: Path to the joblib-serialized sklearn model.
            scaler_path: Path to the joblib-serialized feature scaler.
            label_encoder_path: Path to the joblib-serialized label encoder.

        Returns:
            True if loading succeeded, False otherwise.
        """
        try:
            if not all(os.path.exists(p) for p in [model_path, scaler_path, label_encoder_path]):
                logger.warning("One or more sklearn model files not found.")
                return False

            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.label_encoder = joblib.load(label_encoder_path)
            self.model_type = "sklearn"
            self.is_loaded = True
            logger.info("Scikit-learn model loaded successfully from %s", model_path)
            return True

        except Exception as e:
            logger.error("Failed to load sklearn model: %s", e)
            self.is_loaded = False
            return False

    def load_tensorflow_model(
        self, model_path: str, scaler_path: str, label_encoder_path: str
    ) -> bool:
        """Load a TensorFlow/Keras model with its scaler and label encoder.

        Args:
            model_path: Path to the saved Keras model directory or .keras file.
            scaler_path: Path to the joblib-serialized feature scaler.
            label_encoder_path: Path to the joblib-serialized label encoder.

        Returns:
            True if loading succeeded, False otherwise.
        """
        try:
            if not all(os.path.exists(p) for p in [model_path, scaler_path, label_encoder_path]):
                logger.warning("One or more TensorFlow model files not found.")
                return False

            import tensorflow as tf

            self.model = tf.keras.models.load_model(model_path)
            self.scaler = joblib.load(scaler_path)
            self.label_encoder = joblib.load(label_encoder_path)
            self.model_type = "tensorflow"
            self.is_loaded = True
            logger.info("TensorFlow model loaded successfully from %s", model_path)
            return True

        except Exception as e:
            logger.error("Failed to load TensorFlow model: %s", e)
            self.is_loaded = False
            return False

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """Predict the activity from a pose feature vector.

        Args:
            features: Numpy array of shape (132,) containing pose landmarks.

        Returns:
            Tuple of (activity_label, confidence). Returns ('unknown', 0.0)
            if no model is loaded or prediction fails.
        """
        if not self.is_loaded or features is None:
            return "unknown", 0.0

        try:
            # Reshape and scale features
            features_2d = features.reshape(1, -1)
            if self.scaler is not None:
                features_2d = self.scaler.transform(features_2d)

            if self.model_type == "sklearn":
                return self._predict_sklearn(features_2d)
            elif self.model_type == "tensorflow":
                return self._predict_tensorflow(features_2d)
            else:
                return "unknown", 0.0

        except Exception as e:
            logger.error("Prediction error: %s", e)
            return "unknown", 0.0

    def _predict_sklearn(self, features: np.ndarray) -> tuple[str, float]:
        """Run prediction using the scikit-learn model.

        Args:
            features: Scaled feature array of shape (1, 132).

        Returns:
            Tuple of (activity_label, confidence).
        """
        probabilities = self.model.predict_proba(features)[0]
        max_idx = np.argmax(probabilities)
        confidence = float(probabilities[max_idx])
        label = self.label_encoder.inverse_transform([max_idx])[0]

        if confidence < self.confidence_threshold:
            return "uncertain", confidence

        return str(label), confidence

    def _predict_tensorflow(self, features: np.ndarray) -> tuple[str, float]:
        """Run prediction using the TensorFlow model.

        Args:
            features: Scaled feature array of shape (1, 132).

        Returns:
            Tuple of (activity_label, confidence).
        """
        probabilities = self.model.predict(features, verbose=0)[0]
        max_idx = np.argmax(probabilities)
        confidence = float(probabilities[max_idx])
        label = self.label_encoder.inverse_transform([max_idx])[0]

        if confidence < self.confidence_threshold:
            return "uncertain", confidence

        return str(label), confidence

    def get_all_probabilities(self, features: np.ndarray) -> dict[str, float]:
        """Get prediction probabilities for all activity classes.

        Args:
            features: Numpy array of shape (132,) containing pose landmarks.

        Returns:
            Dictionary mapping activity labels to their probabilities.
        """
        if not self.is_loaded or features is None:
            return {}

        try:
            features_2d = features.reshape(1, -1)
            if self.scaler is not None:
                features_2d = self.scaler.transform(features_2d)

            if self.model_type == "sklearn":
                probabilities = self.model.predict_proba(features_2d)[0]
            elif self.model_type == "tensorflow":
                probabilities = self.model.predict(features_2d, verbose=0)[0]
            else:
                return {}

            labels = self.label_encoder.classes_
            return {str(label): float(prob) for label, prob in zip(labels, probabilities)}

        except Exception as e:
            logger.error("Error getting probabilities: %s", e)
            return {}
