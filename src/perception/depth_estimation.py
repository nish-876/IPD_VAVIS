import time
import math
import numpy as np
import cv2
from typing import Dict, Tuple, Optional, List
from config import (
    FOCAL_LENGTH_X,
    FOCAL_LENGTH_Y,
    OPTICAL_CENTER_X,
    OPTICAL_CENTER_Y,
    OBJECT_HEIGHT_PRIORS,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


class DepthEstimator:
    """
    Monocular 3D spatial coordinate and depth estimator.
    Fuses bounding box geometry, camera pinhole intrinsics, and metric priors
    to compute accurate 3D positions (X, Y, Z meters) and closing velocities (dZ/dt).
    """

    def __init__(
        self,
        fx: float = FOCAL_LENGTH_X,
        fy: float = FOCAL_LENGTH_Y,
        cx: float = OPTICAL_CENTER_X,
        cy: float = OPTICAL_CENTER_Y
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.height_priors = OBJECT_HEIGHT_PRIORS

        # Track history of Z depths: track_id -> [(timestamp, Z)]
        self.depth_history: Dict[int, List[Tuple[float, float]]] = {}
        self.max_history = 10

    def estimate_3d_coordinates(
        self,
        bbox: List[int],
        class_name: str,
        frame_shape: Tuple[int, int] = (FRAME_HEIGHT, FRAME_WIDTH)
    ) -> Tuple[float, float, float]:
        """
        Estimates the metric (X, Y, Z) coordinates of an object in meters relative to camera.
        X: Horizontal offset (meters, negative = left, positive = right)
        Y: Vertical offset (meters, negative = above, positive = below)
        Z: Metric forward distance (meters)
        """
        x1, y1, x2, y2 = bbox
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)

        # Centroid in pixel coordinates
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0

        # Physical prior height for this object category
        h_prior = self.height_priors.get(class_name.lower(), self.height_priors.get("default", 0.50))

        # Pinhole depth model: Z = (f_y * H_real) / h_pixels
        z_estimated = (self.fy * h_prior) / float(box_h)

        # Guard against zero or extreme depths (clamp between 0.25m and 25.0m)
        z_clamped = max(0.25, min(25.0, z_estimated))

        # Back-project to 3D metric space:
        # X = (u - cx) * Z / fx
        # Y = (v - cy) * Z / fy
        x_metric = (u - self.cx) * z_clamped / self.fx
        y_metric = (v - self.cy) * z_clamped / self.fy

        return round(float(x_metric), 2), round(float(y_metric), 2), round(float(z_clamped), 2)

    def update_velocity(self, track_id: int, z_current: float, timestamp: float) -> float:
        """
        Calculates closing velocity (dZ/dt) in meters/second.
        Negative velocity means closing distance (moving towards camera/approaching).
        Positive velocity means opening distance (moving away).
        """
        if track_id not in self.depth_history:
            self.depth_history[track_id] = []

        history = self.depth_history[track_id]
        history.append((timestamp, z_current))

        if len(history) > self.max_history:
            history.pop(0)

        # Require at least 2 points over a minimum delta time
        if len(history) < 2:
            return 0.0

        t_prev, z_prev = history[0]
        dt = timestamp - t_prev
        if dt < 0.05:  # Avoid division by micro-time
            return 0.0

        dz = z_current - z_prev
        velocity = dz / dt  # m/s

        # Moving average / exponential smoothing
        return round(float(velocity), 2)

    def determine_sector(self, x_metric: float, z_metric: float) -> str:
        """
        Maps metric coordinates to spatial sector: 'left', 'center', or 'right'.
        Uses angular field-of-view thresholds rather than arbitrary pixel thirds.
        """
        if z_metric <= 0.01:
            return "center"

        angle_rad = math.atan2(x_metric, z_metric)
        angle_deg = math.degrees(angle_rad)

        if angle_deg < -15.0:
            return "left"
        elif angle_deg > 15.0:
            return "right"
        else:
            return "center"

    def prune_track(self, track_id: int):
        """Cleans history for lost tracks."""
        if track_id in self.depth_history:
            del self.depth_history[track_id]

