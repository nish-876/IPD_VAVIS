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
# YOLO & Tracking Settings
# -----------------------------
YOLO_MODEL = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.5
TRACKER_TYPE = "bytetrack.yaml"

# -----------------------------
# Temporal State & Hysteresis
# -----------------------------
CONFIRMATION_FRAMES = 3           # Consecutive frames to confirm appearance (N)
DISAPPEARANCE_FRAMES = 5          # Consecutive missing frames to confirm disappearance (M)
APPROACH_AREA_THRESHOLD = 1.30    # 30% increase in bbox area indicates approaching
DEPART_AREA_THRESHOLD = 0.70      # 30% decrease in bbox area indicates moving away

# -----------------------------
# Event & Priority Configuration
# -----------------------------
# Priority levels: Higher number = higher priority
# 1-3: Low (Normal) | 4-7: Medium (Important) | 8-10: High (Critical)
EVENT_PRIORITIES = {
    "person_approaching": 10,
    "vehicle_approaching": 10,
    "obstacle_center": 9,
    "person_appeared": 7,
    "vehicle_appeared": 7,
    "person_moved": 6,
    "object_approaching": 6,
    "chair_appeared": 4,
    "bottle_appeared": 3,
    "tv_appeared": 3,
    "object_appeared": 3,
    "object_moved": 2,
    "object_disappeared": 2,
    "default": 1
}

# -----------------------------
# Speech & Event Manager
# -----------------------------
EVENT_TTL_SECONDS = 3.0           # Time-to-live for queued speech before being dropped
EVENT_COOLDOWN_SECONDS = 8.0      # Cooldown before repeating same event for same object class
TTS_ENABLED = True

# -----------------------------
# Telemetry Logging
# -----------------------------
LOG_DIRECTORY = "logs"
LOG_TELEMETRY = True