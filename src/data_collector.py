"""
Data Collector Module.

Records pose landmark feature vectors with activity labels for building
a training dataset. Saves collected samples to CSV files.
"""

import os
import time
import logging
import threading
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCollector:
    """Collects and persists labeled pose data for model training.

    Manages recording sessions where pose features are continuously captured
    and associated with a user-specified activity label.

    Attributes:
        data_path: Filesystem path for the output CSV.
        feature_names: Column names for the pose feature vector.
        is_recording: Whether a recording session is active.
        current_label: Activity label for the current recording session.
        samples_collected: Number of samples gathered in the current session.
    """

    def __init__(self, data_path: str, feature_names: list[str]):
        """Initialize the data collector.

        Args:
            data_path: Path to the CSV file for storing collected data.
            feature_names: List of column names for the 132 pose features.
        """
        self.data_path = data_path
        self.feature_names = feature_names
        self.is_recording = False
        self.current_label: str | None = None
        self.samples_collected = 0
        self._buffer: list[dict] = []
        self._lock = threading.Lock()

        # Ensure the parent directory exists
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)

    def start_recording(self, label: str) -> bool:
        """Begin a recording session for the specified activity.

        Args:
            label: Activity label to associate with collected samples.

        Returns:
            True if recording started successfully, False if already recording.
        """
        if self.is_recording:
            logger.warning("Already recording. Stop current session first.")
            return False

        with self._lock:
            self.current_label = label
            self.samples_collected = 0
            self._buffer = []
            self.is_recording = True

        logger.info("Started recording for activity: %s", label)
        return True

    def stop_recording(self) -> int:
        """Stop the current recording session and flush data to disk.

        Returns:
            Number of samples collected during the session.
        """
        if not self.is_recording:
            logger.warning("No active recording session to stop.")
            return 0

        with self._lock:
            self.is_recording = False
            count = self.samples_collected
            self._flush_buffer()

        logger.info(
            "Stopped recording. Collected %d samples for '%s'.",
            count,
            self.current_label,
        )
        self.current_label = None
        return count

    def add_sample(self, features: np.ndarray) -> bool:
        """Add a single pose feature vector to the current recording.

        Args:
            features: Numpy array of shape (132,) with pose landmark data.

        Returns:
            True if the sample was added, False if not recording or invalid data.
        """
        if not self.is_recording or features is None:
            return False

        if len(features) != len(self.feature_names):
            logger.error(
                "Feature dimension mismatch: expected %d, got %d",
                len(self.feature_names),
                len(features),
            )
            return False

        with self._lock:
            sample = {name: value for name, value in zip(self.feature_names, features)}
            sample["label"] = self.current_label
            sample["timestamp"] = datetime.now().isoformat()
            self._buffer.append(sample)
            self.samples_collected += 1

            # Flush every 100 samples to limit memory usage
            if len(self._buffer) >= 100:
                self._flush_buffer()

        return True

    def _flush_buffer(self):
        """Write buffered samples to the CSV file."""
        if not self._buffer:
            return

        df = pd.DataFrame(self._buffer)
        file_exists = os.path.exists(self.data_path)

        df.to_csv(
            self.data_path,
            mode="a",
            header=not file_exists,
            index=False,
        )

        self._buffer = []
        logger.debug("Flushed %d samples to %s", len(df), self.data_path)

    def get_dataset_stats(self) -> dict:
        """Return statistics about the collected dataset.

        Returns:
            Dictionary with sample counts per label and total count,
            or empty dict if no data file exists.
        """
        if not os.path.exists(self.data_path):
            return {"total_samples": 0, "labels": {}}

        try:
            df = pd.read_csv(self.data_path)
            label_counts = df["label"].value_counts().to_dict()
            return {
                "total_samples": len(df),
                "labels": label_counts,
            }
        except Exception as e:
            logger.error("Error reading dataset stats: %s", e)
            return {"total_samples": 0, "labels": {}, "error": str(e)}

    def clear_data(self) -> bool:
        """Delete all collected data.

        Returns:
            True if data was cleared successfully.
        """
        if self.is_recording:
            logger.warning("Cannot clear data while recording.")
            return False

        try:
            if os.path.exists(self.data_path):
                os.remove(self.data_path)
                logger.info("Collected data cleared.")
            return True
        except Exception as e:
            logger.error("Error clearing data: %s", e)
            return False
