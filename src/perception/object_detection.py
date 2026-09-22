from ultralytics import YOLO
from config import YOLO_MODEL, CONFIDENCE_THRESHOLD, TRACKER_TYPE


class ObjectDetector:
    """
    Object detection and tracking module for VAVIS.
    Responsibilities:
    - Load a pretrained YOLO model
    - Run object tracking on consecutive frames (ByteTrack)
    - Return structured detection & tracking results (with persistent track_id)
    """

    def __init__(self, model_path=YOLO_MODEL, confidence_threshold=CONFIDENCE_THRESHOLD, tracker=TRACKER_TYPE):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.tracker = tracker

    def detect_and_track(self, frame):
        """
        Detect and track objects in a single frame.
        Args:
            frame: OpenCV BGR image
        Returns:
            list: Structured detection & track results
        """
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
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                verbose=False
            )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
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

    def detect(self, frame):
        """
        Alias for detect_and_track to maintain backward compatibility.
        """
        return self.detect_and_track(frame)