import cv2
import time

from src.acquisition.camera import Camera
from src.preprocessing.preprocess import Preprocessor
from src.perception.object_detection import ObjectDetector
from src.temporal.state import TemporalStateStore
from src.temporal.change_detection import ChangeDetector, EventType
from src.decision.event_scoring import EventScorer
from src.decision.event_message import EventMessage
from src.communication.speech import SpeechManager
from src.utils.logger import TelemetryLogger

from config import WINDOW_NAME

camera = Camera()
processor = Preprocessor()
detector = ObjectDetector()
state_store = TemporalStateStore()
change_detector = ChangeDetector()
scorer = EventScorer()
message_generator = EventMessage()
speech = SpeechManager()
telemetry_logger = TelemetryLogger()

if not camera.initialize():
    print("[Error] Failed to initialize camera.")
    exit()

print("[VAVIS] System initialized in Phase 2 mode (Temporal Tracking + Event Manager).")
frame_id = 0
last_event_text = "System Ready"

try:
    while True:
        success, frame = camera.capture_frame()
        if not success:
            break

        frame_id += 1
        now = time.time()

        # 1. Detection & Tracking (ByteTrack)
        detections = detector.detect_and_track(frame)

        # 2. Update Temporal State Store (Hysteresis & Persistence)
        state_store.update(detections, timestamp=now)

        # 3. Detect Discrete Semantic Changes
        events = change_detector.detect_changes(state_store, timestamp=now)

        # 4. Score, Format, and Dispatch Events
        for event in events:
            score = scorer.score(event)

            if scorer.is_significant(event):
                message = message_generator.format_event(event)
                event.message = message
                last_event_text = f"[{event.priority}] {message}"
                print(f"[EVENT] (Prio {event.priority}) (Track {event.track_id}): {message}")

                # Submit to prioritized speech manager
                queued = speech.submit_event(event, message)

                # Log telemetry
                telemetry_logger.log_event(
                    frame_id=frame_id,
                    event=event,
                    change_score=score,
                    spoken=queued,
                    queue_size=speech.get_queue_size()
                )

        # 5. Process clean copy for preprocessed side-by-side display
        processed_frame = processor.process(frame.copy())
        if len(processed_frame.shape) == 2:
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2BGR)

        # 6. Draw Live Bounding Boxes & Tracking Visuals on Frame
        confirmed_ids = {obj.track_id for obj in state_store.get_confirmed_objects()}

        # Draw visual thirds (Left | Center | Right) guide lines
        h, w = frame.shape[:2]
        cv2.line(frame, (int(w / 3), 0), (int(w / 3), h), (100, 100, 100), 1)
        cv2.line(frame, (int(2 * w / 3), 0), (int(2 * w / 3), h), (100, 100, 100), 1)
        cv2.putText(frame, "LEFT", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(frame, "CENTER", (int(w / 3) + 20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(frame, "RIGHT", (int(2 * w / 3) + 20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # Draw all currently active detections and tracked objects
        for obj in state_store.get_all_objects():
            if obj.is_lost():
                continue

            x1, y1, x2, y2 = obj.bbox
            label = obj.class_name
            conf = obj.smoothed_confidence
            track_id = obj.track_id
            pos = obj.position.upper()
            is_confirmed = (track_id in confirmed_ids)

            # Choose color scheme: Red/Orange for Person, Green for Confirmed, Yellow/Cyan for Pending
            if label.lower() == "person":
                color = (0, 140, 255) if is_confirmed else (0, 220, 255)  # Orange for person
            elif is_confirmed:
                color = (0, 255, 0)    # Green for confirmed
            else:
                color = (255, 255, 0)  # Cyan for pending

            # Main Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Corner accents for sleek modern look
            corner_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
            if corner_len > 0:
                cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 4)
                cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 4)
                cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 4)
                cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 4)
                cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 4)
                cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 4)
                cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 4)
                cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 4)

            # High-visibility filled label badge
            tag = f"#{track_id} {label} {conf:.2f} [{pos}]"
            font_scale = 0.50
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            badge_y1 = max(0, y1 - text_h - 8)
            badge_y2 = y1
            cv2.rectangle(frame, (x1, badge_y1), (x1 + text_w + 8, badge_y2), color, -1)
            cv2.putText(
                frame,
                tag,
                (x1 + 4, badge_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),  # Black text on bright colored background
                thickness,
                cv2.LINE_AA
            )

        # 7. Top HUD Dashboard Overlay
        q_size = speech.get_queue_size()
        fps = 1.0 / max(0.001, (time.time() - now))

        # Semi-transparent HUD background on top
        hud_overlay = frame.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, 65), (20, 20, 20), -1)
        cv2.addWeighted(hud_overlay, 0.65, frame, 0.35, 0, frame)

        # Status indicators
        cv2.putText(frame, f"VAVIS Live | FPS: {fps:.1f} | Objects: {len(confirmed_ids)} | Speech Queue: {q_size}",
                    (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Active Event: {last_event_text[:50]}",
                    (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        # Label the side-by-side feeds
        cv2.putText(frame, "LIVE CAMERA FEED", (12, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)
        cv2.putText(processed_frame, "PREPROCESSED FEED", (12, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)

        combined = cv2.hconcat([frame, processed_frame])
        cv2.imshow(WINDOW_NAME, combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break



finally:
    print("[VAVIS] Shutting down...")
    speech.stop()
    telemetry_logger.close()
    camera.release()
    cv2.destroyAllWindows()
    print("[VAVIS] Shutdown complete.")