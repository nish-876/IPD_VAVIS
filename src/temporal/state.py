import time
import threading
from collections import deque
from typing import Dict, List, Optional, Any, Tuple
from config import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CONFIRMATION_FRAMES,
    DISAPPEARANCE_FRAMES,
    APPROACH_AREA_THRESHOLD,
    DEPART_AREA_THRESHOLD,
    SystemMode,
    NavigationSubMode
)
from src.perception.depth_estimation import DepthEstimator


def compute_bbox_position(bbox, frame_width=FRAME_WIDTH):
    """
    Converts bounding-box center into coarse 2D horizontal spatial position.
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2.0
    if center_x < frame_width / 3.0:
        return "left"
    elif center_x < 2.0 * frame_width / 3.0:
        return "center"
    else:
        return "right"


def compute_bbox_area(bbox):
    """
    Computes pixel area of bounding box.
    """
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def compute_iou(box1, box2):
    """
    Computes Intersection-over-Union (IoU) between two bounding boxes.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = compute_bbox_area(box1)
    area2 = compute_bbox_area(box2)
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0
    return intersection / union


class TrackedObjectState:
    """
    Represents the temporal, 2D, and 3D spatial state of a tracked object.
    Maintains metric coordinates (X, Y, Z meters), velocity (dZ/dt), and identity.
    """

    def __init__(
        self,
        track_id: int,
        class_name: str,
        confidence: float,
        bbox: list,
        timestamp: Optional[float] = None,
        x_m: float = 0.0,
        y_m: float = 0.0,
        z_m: float = 2.0,
        v_z: float = 0.0
    ):
        self.track_id = track_id
        self.class_name = class_name
        self.confidence = float(confidence)
        self.confidence_history = deque([self.confidence], maxlen=10)
        self.bbox = bbox
        self.area = compute_bbox_area(bbox)
        self.reference_area = self.area

        # 3D Metric Coordinates in Meters
        self.x_m = x_m
        self.y_m = y_m
        self.z_m = z_m
        self.velocity_z = v_z  # m/s closing speed (negative = closing in, positive = moving away)

        self.position = compute_bbox_position(bbox)
        now = timestamp if timestamp is not None else time.time()
        self.first_seen = now
        self.last_seen = now

        self.consecutive_seen = 1
        self.consecutive_missing = 0

        self.is_confirmed = (CONFIRMATION_FRAMES <= 1)
        self.is_announced = False
        self.last_announced_position = self.position
        self.last_announced_event = None
        self.last_announced_time = 0.0

        # Identity & Custom Labels
        self.person_name: Optional[str] = None
        self.display_name: str = class_name
        self.threat_score: float = 0.0

    def update(
        self,
        confidence: float,
        bbox: list,
        timestamp: Optional[float] = None,
        x_m: float = 0.0,
        y_m: float = 0.0,
        z_m: float = 2.0,
        v_z: float = 0.0
    ):
        """
        Updates object state with fresh observations and 3D coordinates.
        """
        now = timestamp if timestamp is not None else time.time()
        self.confidence = float(confidence)
        self.confidence_history.append(self.confidence)
        self.bbox = bbox
        self.area = compute_bbox_area(bbox)

        # Update 3D Metric Coordinates
        self.x_m = x_m
        self.y_m = y_m
        self.z_m = z_m
        self.velocity_z = v_z

        self.position = compute_bbox_position(bbox)
        self.last_seen = now
        self.consecutive_seen += 1
        self.consecutive_missing = 0

        if not self.is_confirmed and self.consecutive_seen >= CONFIRMATION_FRAMES:
            self.is_confirmed = True

    def mark_missing(self):
        """Marks object as unobserved in the current frame."""
        self.consecutive_seen = 0
        self.consecutive_missing += 1

    def is_lost(self) -> bool:
        """Returns True if object has exceeded the disappearance threshold."""
        return self.consecutive_missing >= DISAPPEARANCE_FRAMES

    @property
    def smoothed_confidence(self) -> float:
        if not self.confidence_history:
            return self.confidence
        return sum(self.confidence_history) / len(self.confidence_history)

    def check_proximity_change(self) -> Optional[str]:
        """
        Detects significant approaching or departing movement
        using both 3D closing velocity (dZ/dt) and 2D bounding box scaling.
        """
        # 1. 3D velocity vector check (dZ/dt < -0.3 m/s = approaching fast)
        if self.velocity_z <= -0.35:
            return "approaching"
        elif self.velocity_z >= 0.35:
            return "moving_away"

        # 2. 2D area ratio check (backup fallback)
        if self.reference_area <= 0:
            return None

        ratio = self.area / float(self.reference_area)
        if ratio >= APPROACH_AREA_THRESHOLD:
            self.reference_area = self.area
            return "approaching"
        elif ratio <= DEPART_AREA_THRESHOLD:
            self.reference_area = self.area
            return "moving_away"

        return None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class": self.class_name,
            "name": self.person_name or self.class_name,
            "confidence": round(self.smoothed_confidence, 2),
            "position": self.position,
            "bbox": self.bbox,
            "coords_3d": {
                "x_m": self.x_m,
                "y_m": self.y_m,
                "z_m": self.z_m,
                "v_z": self.velocity_z
            },
            "is_confirmed": self.is_confirmed,
            "consecutive_seen": self.consecutive_seen,
            "consecutive_missing": self.consecutive_missing,
            "person_name": self.person_name,
            "threat_score": self.threat_score
        }


class SharedStateStore:
    """
    Thread 2: Central In-Memory Shared State Store for VAVIS.
    Thread-safe hub coordinating:
    - Confirmed active 3D tracks (hysteretic temporal filter)
    - User Motion Profile (stationary vs. walking visual flow)
    - Global System Mode (DORMANT, ACTIVE_IDLE, BACKGROUND_ASSIST, NAVIGATION, etc.)
    - Navigation Sub-Modes (DESTINATION, FREEFORM)
    """

    def __init__(self):
        self.lock = threading.RLock()
        self.objects: Dict[int, TrackedObjectState] = {}
        self.untracked_id_counter = 10000
        self.depth_estimator = DepthEstimator()

        # User Motion Profile
        self.user_motion = {
            "is_walking": False,
            "flow_magnitude": 0.0,
            "last_updated": time.time()
        }

        # Global System State
        self.system_mode: SystemMode = SystemMode.ACTIVE_IDLE
        self.nav_submode: NavigationSubMode = NavigationSubMode.FREEFORM
        self.nav_destination: Optional[str] = None
        self.current_waypoint: Optional[str] = "Corridor Entrance"

    def update(self, detections: list, timestamp: Optional[float] = None):
        """
        Thread-safe update with YOLO detections, 3D metric depth projection,
        and track identity continuity.
        """
        now = timestamp if timestamp is not None else time.time()
        matched_track_ids = set()

        with self.lock:
            for det in detections:
                track_id = det.get("track_id")
                class_name = det.get("class", "object")
                conf = det.get("confidence", 0.0)
                bbox = det.get("bbox")

                if bbox is None:
                    continue

                # 1. 3D Metric Coordinate Estimation
                x_m, y_m, z_m = self.depth_estimator.estimate_3d_coordinates(bbox, class_name)

                # 2. Track Association via IoU if YOLO tracker did not assign track_id
                if track_id is None:
                    best_iou = 0.0
                    best_id = None
                    for existing_id, obj_state in self.objects.items():
                        if obj_state.class_name == class_name and existing_id not in matched_track_ids:
                            iou = compute_iou(bbox, obj_state.bbox)
                            if iou > best_iou and iou > 0.3:
                                best_iou = iou
                                best_id = existing_id

                    if best_id is not None:
                        track_id = best_id
                    else:
                        self.untracked_id_counter += 1
                        track_id = self.untracked_id_counter

                # 3. Calculate closing velocity dZ/dt
                v_z = self.depth_estimator.update_velocity(track_id, z_m, now)

                # 4. Update or Instantiate Track State
                if track_id in self.objects:
                    self.objects[track_id].update(
                        conf, bbox, now, x_m=x_m, y_m=y_m, z_m=z_m, v_z=v_z
                    )
                else:
                    new_state = TrackedObjectState(
                        track_id, class_name, conf, bbox, now,
                        x_m=x_m, y_m=y_m, z_m=z_m, v_z=v_z
                    )

                    # Identity continuity: inherit person_name from recent overlapping track
                    if class_name.lower() == "person":
                        for old_obj in self.objects.values():
                            if old_obj.class_name.lower() == "person" and getattr(old_obj, "person_name", None):
                                if compute_iou(bbox, old_obj.bbox) > 0.15:
                                    new_state.person_name = old_obj.person_name
                                    new_state.display_name = old_obj.person_name
                                    break

                    self.objects[track_id] = new_state

                matched_track_ids.add(track_id)

            # Mark missing tracks
            for tid, obj_state in list(self.objects.items()):
                if tid not in matched_track_ids:
                    obj_state.mark_missing()

    def update_user_motion(self, is_walking: bool, flow_magnitude: float):
        with self.lock:
            self.user_motion["is_walking"] = is_walking
            self.user_motion["flow_magnitude"] = flow_magnitude
            self.user_motion["last_updated"] = time.time()

    set_user_motion = update_user_motion

    def get_user_motion(self) -> dict:
        with self.lock:
            return dict(self.user_motion)

    def set_system_mode(self, mode: SystemMode):
        with self.lock:
            self.system_mode = mode

    set_mode = set_system_mode

    def get_system_mode(self) -> SystemMode:
        with self.lock:
            return self.system_mode

    get_mode = get_system_mode

    def set_nav_submode(self, submode: NavigationSubMode, destination: Optional[str] = None):
        with self.lock:
            self.nav_submode = submode
            if destination:
                self.nav_destination = destination

    def get_nav_submode(self) -> NavigationSubMode:
        with self.lock:
            return self.nav_submode

    def get_nav_state(self) -> Tuple[NavigationSubMode, Optional[str], Optional[str]]:
        with self.lock:
            return self.nav_submode, self.nav_destination, self.current_waypoint

    def get_confirmed_objects(self) -> List[TrackedObjectState]:
        with self.lock:
            return [
                obj for obj in self.objects.values()
                if obj.is_confirmed and not obj.is_lost()
            ]

    def get_all_objects(self) -> List[TrackedObjectState]:
        with self.lock:
            return list(self.objects.values())

    def prune_lost_objects(self) -> List[TrackedObjectState]:
        lost_objects = []
        with self.lock:
            for tid, obj in list(self.objects.items()):
                if obj.is_lost():
                    lost_objects.append(obj)
                    self.depth_estimator.prune_track(tid)
                    del self.objects[tid]
        return lost_objects


# Backward Compatibility Alias
TemporalStateStore = SharedStateStore