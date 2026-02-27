"""
Flask Application for Real-Time Human Activity Recognition.

Serves the web interface and provides API endpoints for video streaming,
data collection, model training, and activity status queries.
"""

import os
import logging
import threading

from flask import Flask, Response, render_template, jsonify, request

from config import Config
from src.video_stream import VideoStream
from src.data_collector import DataCollector
from src.pose_estimator import PoseEstimator
from src.model_trainer import ModelTrainer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------
Config.ensure_directories()

app = Flask(__name__)
app.secret_key = Config.SECRET_KEY

# Global instances
video_stream = VideoStream(
    camera_index=Config.CAMERA_INDEX,
    frame_width=Config.FRAME_WIDTH,
    frame_height=Config.FRAME_HEIGHT,
)

# Build feature names from a temporary PoseEstimator (no camera needed)
_temp_estimator = PoseEstimator()
_feature_names = _temp_estimator.get_feature_names()
_temp_estimator.release()

data_collector = DataCollector(
    data_path=Config.COLLECTED_DATA_PATH,
    feature_names=_feature_names,
)

# Training state
_training_lock = threading.Lock()
_training_status = {"is_training": False, "result": None}


# ---------------------------------------------------------------------------
# Attempt to load existing model on startup
# ---------------------------------------------------------------------------
def _load_model():
    """Try to load a previously trained model."""
    loaded = video_stream.classifier.load_sklearn_model(
        Config.SKLEARN_MODEL_PATH,
        Config.SCALER_PATH,
        Config.LABEL_ENCODER_PATH,
    )
    if loaded:
        logger.info("Pre-trained sklearn model loaded at startup.")
    else:
        logger.info("No pre-trained model found. System will show pose only.")


_load_model()


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Render the main dashboard page."""
    return render_template(
        "index.html",
        activities=Config.ACTIVITY_LABELS,
    )


# ---------------------------------------------------------------------------
# Routes — Video
# ---------------------------------------------------------------------------
@app.route("/video_feed")
def video_feed():
    """Stream MJPEG video from the webcam processing pipeline."""
    if not video_stream.is_running:
        video_stream.start()
    return Response(
        video_stream.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# Routes — API
# ---------------------------------------------------------------------------
@app.route("/api/status")
def api_status():
    """Return the current activity detection status as JSON."""
    status = video_stream.get_status()
    status["recording"] = data_collector.is_recording
    status["recording_label"] = data_collector.current_label
    status["samples_collected"] = data_collector.samples_collected
    return jsonify(status)


@app.route("/api/start_recording", methods=["POST"])
def api_start_recording():
    """Begin collecting labeled pose data.

    Expects JSON body: {"label": "<activity_name>"}
    """
    data = request.get_json(silent=True) or {}
    label = data.get("label", "").strip()

    if not label:
        return jsonify({"success": False, "error": "Activity label is required."}), 400

    if label not in Config.ACTIVITY_LABELS:
        return jsonify({"success": False, "error": f"Unknown label: {label}"}), 400

    success = data_collector.start_recording(label)
    if not success:
        return jsonify({"success": False, "error": "Already recording."}), 409

    # Start a background thread that continuously feeds pose features
    def _record_loop():
        import time
        interval = Config.COLLECTION_INTERVAL_MS / 1000.0
        while data_collector.is_recording:
            features = video_stream.current_features
            if features is not None:
                data_collector.add_sample(features)
            time.sleep(interval)

    threading.Thread(target=_record_loop, daemon=True).start()

    return jsonify({"success": True, "label": label})


@app.route("/api/stop_recording", methods=["POST"])
def api_stop_recording():
    """Stop the current data collection session."""
    count = data_collector.stop_recording()
    return jsonify({"success": True, "samples_collected": count})


@app.route("/api/dataset_stats")
def api_dataset_stats():
    """Return statistics about collected training data."""
    stats = data_collector.get_dataset_stats()
    return jsonify(stats)


@app.route("/api/clear_data", methods=["POST"])
def api_clear_data():
    """Delete all collected training data."""
    success = data_collector.clear_data()
    return jsonify({"success": success})


@app.route("/api/train", methods=["POST"])
def api_train():
    """Trigger model training in a background thread.

    Optional JSON body: {"model_type": "sklearn" | "tensorflow"}
    """
    global _training_status

    if _training_status["is_training"]:
        return jsonify({"success": False, "error": "Training already in progress."}), 409

    data = request.get_json(silent=True) or {}
    model_type = data.get("model_type", "sklearn")

    def _train():
        global _training_status
        with _training_lock:
            _training_status = {"is_training": True, "result": None}

            trainer = ModelTrainer(
                data_path=Config.COLLECTED_DATA_PATH,
                model_dir=Config.MODEL_DIR,
                test_size=Config.TEST_SIZE,
                random_state=Config.RANDOM_STATE,
            )

            if model_type == "tensorflow":
                result = trainer.train_neural_network(
                    epochs=Config.NN_EPOCHS,
                    batch_size=Config.NN_BATCH_SIZE,
                )
            else:
                result = trainer.train_random_forest(
                    n_estimators=Config.RF_N_ESTIMATORS,
                    max_depth=Config.RF_MAX_DEPTH,
                )

            _training_status = {"is_training": False, "result": result}

            # Reload the model into the classifier
            if result.get("success"):
                _load_model()

    threading.Thread(target=_train, daemon=True).start()

    return jsonify({"success": True, "message": f"Training started ({model_type})."})


@app.route("/api/training_status")
def api_training_status():
    """Return the current model training status."""
    return jsonify(_training_status)


@app.route("/api/activities")
def api_activities():
    """Return the list of supported activity labels."""
    return jsonify({"activities": Config.ACTIVITY_LABELS})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        video_stream.start()
        app.run(
            host=Config.HOST,
            port=Config.PORT,
            debug=Config.DEBUG,
            threaded=True,
            use_reloader=False,
        )
    finally:
        video_stream.stop()
