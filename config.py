# ================================================================================
# EMOTION DETECTION CONFIG
# Centralized configuration for the entire application
# ================================================================================

import os

# ================================================================================
# MODEL CONFIGURATION
# ================================================================================

MODEL_PATH = os.getenv("MODEL_PATH", "emotion_model.h5")

# Expected input dimensions for the trained model
MODEL_INPUT_SIZE = (48, 48)

# 7 basic emotions from FER2013 dataset
EMOTION_LABELS = [
    "Angry",      # 0
    "Disgust",    # 1
    "Fear",       # 2
    "Happy",      # 3
    "Neutral",    # 4
    "Sad",        # 5
    "Surprise"    # 6
]

# ================================================================================
# FACE DETECTION CONFIGURATION
# ================================================================================

# Haar Cascade for face detection (built-in with OpenCV)
FACE_CASCADE_PATH = os.getenv(
    "FACE_CASCADE_PATH",
    "haarcascade_frontalface_default.xml"
)

# Face detection parameters
FACE_DETECTION_SCALE_FACTOR = 1.1       # How much image size is reduced
FACE_DETECTION_MIN_NEIGHBORS = 5        # How many neighbors should detect area
FACE_DETECTION_MIN_SIZE = (60, 60)      # Minimum face size in pixels

# ================================================================================
# SMOOTHING & STABILIZATION
# ================================================================================

# Temporal smoothing: average predictions over N frames
SMOOTHING_WINDOW = 5

# Stabilization: require N consistent predictions before switching emotion
STABILIZATION_THRESHOLD = 4

# Max missing frames before resetting emotion state
MAX_MISSING_FRAMES = 6

# ================================================================================
# WEB APP CONFIGURATION
# ================================================================================

# Flask app settings
FLASK_HOST = "0.0.0.0"
FLASK_PORT = int(os.getenv("PORT", 5000))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

# Max upload size: 4 MB
MAX_CONTENT_LENGTH = 4 * 1024 * 1024

# Webcam capture interval in milliseconds
WEBCAM_CAPTURE_INTERVAL_MS = 350

# ================================================================================
# DESKTOP APP CONFIGURATION
# ================================================================================

# Desktop window size
DESKTOP_WINDOW_WIDTH = 800
DESKTOP_WINDOW_HEIGHT = 600

# Process every N frames for better performance
PROCESS_EVERY_N_FRAMES = 2

# ================================================================================
# PERFORMANCE & OPTIMIZATION
# ================================================================================

# Use TensorFlow optimization (disable for compatibility if needed)
TF_ENABLE_ONEDNN_OPTS = os.getenv("TF_ENABLE_ONEDNN_OPTS", "1")

# Number of threads for CPU operations
TF_NUM_THREADS = int(os.getenv("TF_NUM_THREADS", "4"))

# ================================================================================
# LOGGING
# ================================================================================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
