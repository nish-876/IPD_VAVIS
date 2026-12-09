# ============================================================
# VAVIS Configuration File
# Visual Assistant for Visually Impaired Students
# ============================================================
from enum import Enum


# -----------------------------
# System Modes (State Machine)
# -----------------------------
class SystemMode(str, Enum):
    DORMANT = "DORMANT"
    ACTIVE_IDLE = "ACTIVE_IDLE"
    BACKGROUND_ASSIST = "BACKGROUND_ASSIST"
    NAVIGATION = "NAVIGATION"
    CLASSROOM_EXPLORATION = "CLASSROOM_EXPLORATION"
    TEXT_READER = "TEXT_READER"


class NavigationSubMode(str, Enum):
    DESTINATION = "DESTINATION"
    FREEFORM = "FREEFORM"


# -----------------------------
# Camera Configuration
# -----------------------------
CAMERA_INDEX = 0                  # Default physical webcam (0 = built-in webcam)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 30

# -----------------------------
# Camera 3D Pinhole Intrinsics
# (Standard 640x480 webcam FOV ~ 60-70 deg)
# -----------------------------
FOCAL_LENGTH_X = 580.0            # fx in pixels
FOCAL_LENGTH_Y = 580.0            # fy in pixels
OPTICAL_CENTER_X = 320.0          # cx in pixels
OPTICAL_CENTER_Y = 240.0          # cy in pixels
CAMERA_MOUNT_HEIGHT_M = 1.4       # Typical chest/handheld mount height in meters

# Typical physical heights (meters) for depth triangulation prior
OBJECT_HEIGHT_PRIORS = {
    "person": 1.70,
    "chair": 0.85,
    "table": 0.75,
    "desk": 0.75,
    "bottle": 0.25,
    "cup": 0.12,
    "laptop": 0.25,
    "backpack": 0.45,
    "tv": 0.60,
    "door": 2.05,
    "bicycle": 1.05,
    "default": 0.50
}

# -----------------------------
# Display Configuration
# -----------------------------
WINDOW_NAME = "VAVIS Multi-Agent Spatial Assistant"

# -----------------------------
# Image Preprocessing Pipeline
# -----------------------------
PREPROCESSING_PIPELINE = [
    "resize",
    "grayscale",
    "histogram_equalization",
]

RESIZE_DIMENSIONS = (FRAME_WIDTH, FRAME_HEIGHT)
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 0

# -----------------------------
# YOLO & Tracking Settings
# -----------------------------
YOLO_MODEL = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.40
TRACKER_TYPE = "bytetrack.yaml"

# -----------------------------
# Temporal State & Hysteresis
# -----------------------------
CONFIRMATION_FRAMES = 3           # Consecutive frames to confirm appearance (N)
DISAPPEARANCE_FRAMES = 5          # Consecutive missing frames to confirm disappearance (M)
APPROACH_AREA_THRESHOLD = 1.25    # 25% increase in bbox area indicates approaching
DEPART_AREA_THRESHOLD = 0.75      # 25% decrease in bbox area indicates moving away

# -----------------------------
# User Motion & Optical Flow
# -----------------------------
USER_MOTION_FLOW_THRESHOLD = 4.0  # Mean optical flow magnitude indicating user is walking
USER_MOTION_WINDOW_SIZE = 10      # Number of frame displacements to average

# -----------------------------
# Event & Priority Configuration
# -----------------------------
# Audio Priority Levels:
# 1 = Highest (Emergency safety hazard overrides)
# 2 = Medium (Navigation turn-by-turn guidance)
# 3 = Lowest (General descriptions & scene summaries)
PRIORITY_EMERGENCY = 1
PRIORITY_NAVIGATION = 2
PRIORITY_GENERAL = 3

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
# 4-Factor Threat Equation Weights
# Score = BaseRisk * (1 / Z) * ClosingVelocityFactor * SectorWeight
# -----------------------------
BASE_CLASS_RISK_WEIGHTS = {
    "person": 1.4,
    "vehicle": 2.0,
    "car": 2.0,
    "bicycle": 1.6,
    "motorcycle": 1.8,
    "chair": 1.0,
    "table": 1.1,
    "desk": 1.1,
    "door": 0.8,
    "stairs": 2.5,
    "default": 1.0
}

SECTOR_WEIGHTS = {
    "center": 1.5,
    "left": 1.0,
    "right": 1.0
}

# Cognitive Load Thresholds
HAZARD_SCORE_WALKING_THRESHOLD = 4.5    # Strict threshold when walking (suppress static clutter)
HAZARD_SCORE_STATIONARY_THRESHOLD = 2.0 # Sensitive threshold when standing still

# -----------------------------
# Speech & Event Manager
# -----------------------------
EVENT_TTL_SECONDS = 3.5           # Time-to-live for queued speech before being dropped
EVENT_COOLDOWN_SECONDS = 6.0      # Cooldown before repeating same event for same entity
TTS_ENABLED = True

# -----------------------------
# Navigation & Blueprint Paths
# -----------------------------
BLUEPRINT_FILE_PATH = "src/navigation/data/academic_blueprint.json"

# -----------------------------
# Telemetry Logging
# -----------------------------
LOG_DIRECTORY = "logs"
LOG_TELEMETRY = True