import time
from collections import deque
from config import (
    FRAME_WIDTH,
    CONFIRMATION_FRAMES,
    DISAPPEARANCE_FRAMES,
    APPROACH_AREA_THRESHOLD,
    DEPART_AREA_THRESHOLD
)


def compute_bbox_position(bbox, frame_width=FRAME_WIDTH):
    """
    Converts the bounding-box center into a coarse spatial position.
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
    Computes pixel area of the bounding box.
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
    Represents the temporal and spatial state of a tracked object across time.
    """

    def __init__(self, track_id, class_name, confidence, bbox, timestamp=None):
        self.track_id = track_id
        self.class_name = class_name
        self.confidence = float(confidence)
        self.confidence_history = deque([self.confidence], maxlen=10)
        self.bbox = bbox
        self.position = compute_bbox_position(bbox)
        self.area = compute_bbox_area(bbox)
        self.reference_area = self.area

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

    def update(self, confidence, bbox, timestamp=None):
        """
        Updates object state with fresh observation.
        """
        now = timestamp if timestamp is not None else time.time()
        self.confidence = float(confidence)
        self.confidence_history.append(self.confidence)
        self.bbox = bbox
        self.position = compute_bbox_position(bbox)
        self.area = compute_bbox_area(bbox)

        self.last_seen = now
        self.consecutive_seen += 1
        self.consecutive_missing = 0

        if not self.is_confirmed and self.consecutive_seen >= CONFIRMATION_FRAMES:
            self.is_confirmed = True

    def mark_missing(self):
        """
        Marks that this object was not detected in the current frame.
        """
        self.consecutive_seen = 0
        self.consecutive_missing += 1

    def is_lost(self):
        """
        Returns True if missing for more than the disappearance threshold.
        """
        return self.consecutive_missing >= DISAPPEARANCE_FRAMES

    @property
    def smoothed_confidence(self):
        """
        Average confidence over recent observation window.
        """
        if not self.confidence_history:
            return self.confidence
        return sum(self.confidence_history) / len(self.confidence_history)

    def check_proximity_change(self):
        """
        Checks if the object is significantly approaching or moving away.
        Returns: 'approaching', 'moving_away', or None
        """
        if self.reference_area <= 0:
            return None

        ratio = self.area / float(self.reference_area)
        if ratio >= APPROACH_AREA_THRESHOLD:
            self.reference_area = self.area  # Reset reference to avoid continuous firing
            return "approaching"
        elif ratio <= DEPART_AREA_THRESHOLD:
            self.reference_area = self.area
            return "moving_away"
        return None

    def to_dict(self):
        return {
            "track_id": self.track_id,
            "type": self.class_name,
            "class": self.class_name,
            "confidence": round(self.smoothed_confidence, 2),
            "position": self.position,
            "bbox": self.bbox,
            "area": self.area,
            "is_confirmed": self.is_confirmed,
            "consecutive_seen": self.consecutive_seen,
            "consecutive_missing": self.consecutive_missing
        }


class TemporalStateStore:
    """
    Maintains the historical and current state of all objects in the scene.
    Applies temporal confirmation (hysteresis), track persistence, and cleanup.
    """

    def __init__(self):
        self.objects = {}  # track_id -> TrackedObjectState
        self.untracked_id_counter = 10000

    def update(self, detections, timestamp=None):
        """
        Updates the store with the latest frame's detections.
        Matches untracked detections if track_id is missing using spatial IoU.
        """
        now = timestamp if timestamp is not None else time.time()
        matched_track_ids = set()

        for det in detections:
            track_id = det.get("track_id")
            class_name = det.get("class")
            conf = det.get("confidence", 0.0)
            bbox = det.get("bbox")

            # If track_id not provided by YOLO tracker, associate via IoU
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

            if track_id in self.objects:
                self.objects[track_id].update(conf, bbox, now)
            else:
                self.objects[track_id] = TrackedObjectState(
                    track_id, class_name, conf, bbox, now
                )

            matched_track_ids.add(track_id)

        # Mark unmatched existing objects as missing
        for tid, obj_state in list(self.objects.items()):
            if tid not in matched_track_ids:
                obj_state.mark_missing()

    def get_confirmed_objects(self):
        """
        Returns list of all active objects that passed confirmation threshold and are not lost.
        """
        return [
            obj for obj in self.objects.values()
            if obj.is_confirmed and not obj.is_lost()
        ]

    def get_all_objects(self):
        """
        Returns all tracked objects regardless of confirmation.
        """
        return list(self.objects.values())

    def prune_lost_objects(self):
        """
        Removes tracks that have exceeded the disappearance threshold.
        Returns the list of pruned TrackedObjectState instances.
        """
        lost_objects = []
        for tid, obj in list(self.objects.items()):
            if obj.is_lost():
                lost_objects.append(obj)
                del self.objects[tid]
        return lost_objects


# Backward compatibility alias
class SemanticState:
    """
    Wrapper around TemporalStateStore or raw snapshot for compatibility.
    """
    def __init__(self, detections_or_objects):
        if detections_or_objects and isinstance(detections_or_objects[0], TrackedObjectState):
            self.objects = [obj.to_dict() for obj in detections_or_objects]
        else:
            self.objects = []
            for d in detections_or_objects:
                bbox = d.get("bbox", [0, 0, 0, 0])
                self.objects.append({
                    "track_id": d.get("track_id"),
                    "type": d.get("class"),
                    "class": d.get("class"),
                    "confidence": d.get("confidence", 0.0),
                    "position": compute_bbox_position(bbox),
                    "bbox": bbox,
                    "is_confirmed": True
                })

    def get_objects(self):
        return self.objects