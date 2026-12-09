import threading
from ultralytics import YOLO
from config import YOLO_MODEL, CONFIDENCE_THRESHOLD, TRACKER_TYPE


class ObjectDetector:
    """
    Object detection and tracking module for VAVIS.
    Responsibilities:
    - Load a pretrained YOLO model
    - Run object tracking on consecutive frames (ByteTrack)
    - Return structured detection & tracking results (with persistent track_id)
    - Thread-safe model inference & embedding extraction
    """

    def __init__(self, model_path=YOLO_MODEL, confidence_threshold=CONFIDENCE_THRESHOLD, tracker=TRACKER_TYPE):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.tracker = tracker
        self.lock = threading.RLock()

    def detect_and_track(self, frame):
        """
        Detect and track objects in a single frame.
        Args:
            frame: OpenCV BGR image
        Returns:
            list: Structured detection & track results
        """
        with self.lock:
            try:
                results = self.model.track(
                    frame,
                    conf=self.confidence_threshold,
                    persist=True,
                    tracker=self.tracker,
                    verbose=False
                )
            except Exception:
                # Fallback to standard detect if tracking fails
                try:
                    results = self.model(
                        frame,
                        conf=self.confidence_threshold,
                        verbose=False
                    )
                except Exception:
                    return []

        detections = []

        for result in results:
            # Defensive check: ensure result is a Results object with boxes attribute
            if not hasattr(result, "boxes") or result.boxes is None:
                continue

            boxes = result.boxes
            if len(boxes) == 0:
                continue

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else None

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "track_id": track_id,
                    "class": result.names[class_id],
                    "confidence": confidence,
                    "bbox": [
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ]
                })

        return detections

    def embed(self, crop):
        """
        Thread-safe neural feature embedding extraction using the underlying YOLO model.
        """
        with self.lock:
            if hasattr(self.model, "embed"):
                try:
                    return self.model.embed(crop)
                except Exception:
                    return None
            return None

    def detect(self, frame):
        """
        Alias for detect_and_track to maintain backward compatibility.
        """
        return self.detect_and_track(frame)