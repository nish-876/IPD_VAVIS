import csv
import os
import time
from datetime import datetime
from config import LOG_DIRECTORY, LOG_TELEMETRY


class TelemetryLogger:
    """
    Logs structured frame-by-frame and event-by-event metrics for evaluation.
    Columns: timestamp, frame_id, track_id, class_name, confidence, event_type, priority, change_score, spoken, queue_size
    """

    def __init__(self, log_dir=LOG_DIRECTORY, enabled=LOG_TELEMETRY):
        self.enabled = enabled
        self.log_dir = log_dir
        self.file_path = None
        self.csv_file = None
        self.csv_writer = None

        if self.enabled:
            os.makedirs(self.log_dir, exist_ok=True)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.file_path = os.path.join(self.log_dir, f"session_{timestamp_str}.csv")
            self.csv_file = open(self.file_path, mode="w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "timestamp",
                "frame_id",
                "track_id",
                "class_name",
                "confidence",
                "event_type",
                "priority",
                "change_score",
                "spoken",
                "queue_size"
            ])
            self.csv_file.flush()

    def log_event(self, frame_id, event, change_score=0.0, spoken=True, queue_size=0):
        """
        Logs a generated SceneEvent.
        """
        if not self.enabled or self.csv_writer is None:
            return

        self.csv_writer.writerow([
            round(time.time(), 3),
            frame_id,
            event.track_id if hasattr(event, "track_id") else "",
            event.class_name if hasattr(event, "class_name") else "",
            round(event.confidence, 3) if hasattr(event, "confidence") else "",
            event.event_type if hasattr(event, "event_type") else "",
            event.priority if hasattr(event, "priority") else "",
            round(change_score, 3),
            1 if spoken else 0,
            queue_size
        ])
        self.csv_file.flush()

    def close(self):
        if self.csv_file and not self.csv_file.closed:
            self.csv_file.flush()
            self.csv_file.close()
