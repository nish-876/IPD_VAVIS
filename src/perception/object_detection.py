from ultralytics import YOLO


class ObjectDetector:
    """
    Object detection module for VAVIS.
    Responsibilities:
    - Load a pretrained YOLO model
    - Run object detection on a frame
    - Return structured detection results
    """

    def __init__(self, model_path="yolo11n.pt", confidence_threshold=0.5):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame):
        """
        Detect objects in a single frame.
        Args:
            frame: OpenCV BGR image
        Returns:
            list: Structured detection results
        """

        results = self.model(
            frame,
            conf=self.confidence_threshold,
            verbose=False
        )

        detections = []

        for result in results:

            boxes = result.boxes

            for box in boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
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