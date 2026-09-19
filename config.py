# ============================================================
# VAVIS Configuration File
# Visual Assistant for Visually Impaired Students
# ============================================================

# -----------------------------
# Camera Configuration
# -----------------------------
CAMERA_INDEX = 0                  # Default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 30

# -----------------------------
# Display Configuration
# -----------------------------
WINDOW_NAME = "VAVIS Camera Feed"

# -----------------------------
# Image Preprocessing Pipeline
# (Order matters)
# -----------------------------
PREPROCESSING_PIPELINE = [
    "resize",
    #"gaussian_blur",
    "grayscale",
    "histogram_equalization",
    # "normalize",
]

# -----------------------------
# Resize
# -----------------------------
RESIZE_DIMENSIONS = (FRAME_WIDTH, FRAME_HEIGHT)

# -----------------------------
# Gaussian Blur
# -----------------------------
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 0

# -----------------------------
# Future Settings
# (Leave commented for now)
# -----------------------------

# YOLO_MODEL = "yolov8n.pt"
# OCR_ENGINE = "EasyOCR"
# CONFIDENCE_THRESHOLD = 0.5
# TTS_ENGINE = "pyttsx3"

# -----------------------------
# Event Decision
# -----------------------------
CHANGE_THRESHOLD = 1