"""
Model Trainer Module.

Loads collected pose data, trains a Random Forest classifier (and optionally
a neural network), evaluates performance, and saves the trained model artifacts.
"""

import os
import logging
import json
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trains and evaluates activity classification models.

    Supports training a scikit-learn Random Forest and an optional
    TensorFlow/Keras neural network from collected pose landmark data.

    Attributes:
        data_path: Path to the collected CSV training data.
        model_dir: Directory where trained model artifacts are saved.
        test_size: Fraction of data reserved for testing.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        data_path: str,
        model_dir: str,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        """Initialize the model trainer.

        Args:
            data_path: Path to the CSV file with labeled pose features.
            model_dir: Directory to save trained models and artifacts.
            test_size: Proportion of data to hold out for evaluation.
            random_state: Random seed for reproducibility.
        """
        self.data_path = data_path
        self.model_dir = model_dir
        self.test_size = test_size
        self.random_state = random_state

        os.makedirs(self.model_dir, exist_ok=True)

    def load_data(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Load and prepare training data from the CSV file.

        Returns:
            Tuple of (features, labels) numpy arrays, or None if loading fails.
        """
        if not os.path.exists(self.data_path):
            logger.error("Training data not found at %s", self.data_path)
            return None

        try:
            df = pd.read_csv(self.data_path)

            if "label" not in df.columns:
                logger.error("CSV file missing 'label' column.")
                return None

            # Drop non-feature columns
            drop_cols = [c for c in ["label", "timestamp"] if c in df.columns]
            X = df.drop(columns=drop_cols).values.astype(np.float32)
            y = df["label"].values

            logger.info(
                "Loaded %d samples with %d features across %d classes.",
                X.shape[0],
                X.shape[1],
                len(np.unique(y)),
            )
            return X, y

        except Exception as e:
            logger.error("Error loading training data: %s", e)
            return None

    def train_random_forest(
        self,
        n_estimators: int = 200,
        max_depth: int | None = 20,
    ) -> dict:
        """Train a Random Forest classifier.

        Args:
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of each tree (None for unlimited).

        Returns:
            Dictionary with training results including accuracy and
            classification report, or error information.
        """
        data = self.load_data()
        if data is None:
            return {"success": False, "error": "Failed to load training data."}

        X, y = data

        if len(np.unique(y)) < 2:
            return {"success": False, "error": "Need at least 2 different activity classes."}

        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_encoded,
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train
        logger.info("Training Random Forest with %d estimators...", n_estimators)
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred,
            target_names=label_encoder.classes_,
            output_dict=True,
        )
        report_text = classification_report(
            y_test, y_pred,
            target_names=label_encoder.classes_,
        )

        # Save artifacts
        model_path = os.path.join(self.model_dir, "activity_rf_model.joblib")
        scaler_path = os.path.join(self.model_dir, "feature_scaler.joblib")
        encoder_path = os.path.join(self.model_dir, "label_encoder.joblib")

        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(label_encoder, encoder_path)

        logger.info("Random Forest accuracy: %.4f", accuracy)
        logger.info("\n%s", report_text)

        results = {
            "success": True,
            "model_type": "RandomForest",
            "accuracy": float(accuracy),
            "classification_report": report,
            "report_text": report_text,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "classes": list(label_encoder.classes_),
            "model_path": model_path,
            "timestamp": datetime.now().isoformat(),
        }

        # Save training results as JSON
        results_path = os.path.join(self.model_dir, "training_results.json")
        with open(results_path, "w") as f:
            # Convert numpy types for JSON serialization
            json.dump(results, f, indent=2, default=str)

        return results

    def train_neural_network(
        self,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> dict:
        """Train a TensorFlow/Keras neural network classifier.

        Args:
            epochs: Number of training epochs.
            batch_size: Training batch size.

        Returns:
            Dictionary with training results or error information.
        """
        try:
            import tensorflow as tf
        except ImportError:
            return {"success": False, "error": "TensorFlow not installed."}

        data = self.load_data()
        if data is None:
            return {"success": False, "error": "Failed to load training data."}

        X, y = data

        if len(np.unique(y)) < 2:
            return {"success": False, "error": "Need at least 2 different activity classes."}

        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        num_classes = len(label_encoder.classes_)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_encoded,
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Build model
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ])

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        logger.info("Training neural network for %d epochs...", epochs)

        history = model.fit(
            X_train_scaled, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            verbose=1,
        )

        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
        y_pred = np.argmax(model.predict(X_test_scaled, verbose=0), axis=1)

        report_text = classification_report(
            y_test, y_pred,
            target_names=label_encoder.classes_,
        )

        # Save artifacts
        model_path = os.path.join(self.model_dir, "activity_nn_model.keras")
        scaler_path = os.path.join(self.model_dir, "feature_scaler.joblib")
        encoder_path = os.path.join(self.model_dir, "label_encoder.joblib")

        model.save(model_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(label_encoder, encoder_path)

        logger.info("Neural Network accuracy: %.4f", test_accuracy)
        logger.info("\n%s", report_text)

        return {
            "success": True,
            "model_type": "NeuralNetwork",
            "accuracy": float(test_accuracy),
            "test_loss": float(test_loss),
            "report_text": report_text,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "classes": list(label_encoder.classes_),
            "model_path": model_path,
            "timestamp": datetime.now().isoformat(),
        }
