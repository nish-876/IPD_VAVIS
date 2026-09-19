class SemanticState:
    """
    Represents the semantic state of the current scene.
    """
    def __init__(self, detections):
        self.objects = []

        for detection in detections:
            self.objects.append({
                "type": detection["class"],
                "confidence": detection["confidence"],
                "position": self._get_position(detection["bbox"]),
                "bbox": detection["bbox"]
            })

    def _get_position(self, bbox):
        """
        Converts the bounding-box center into a coarse spatial position.
        """

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2

        # Assuming the camera frame is 640 pixels wide.
        # We will make this configurable later.
        if center_x < 640 / 3:
            return "left"

        elif center_x < 2 * 640 / 3:
            return "center"

        else:
            return "right"

    def get_objects(self):
        return self.objects