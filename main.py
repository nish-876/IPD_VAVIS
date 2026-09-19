import cv2

from src.acquisition.camera import Camera
from src.preprocessing.preprocess import Preprocessor
from src.perception.object_detection import ObjectDetector
from src.temporal.state import SemanticState
from src.temporal.change_detection import ChangeDetector
from src.decision.event_scoring import EventScorer
from src.decision.event_message import EventMessage
from src.communication.speech import Speech

from config import WINDOW_NAME

camera = Camera()
processor = Preprocessor()
detector = ObjectDetector()
change_detector = ChangeDetector()
scorer = EventScorer()
message_generator = EventMessage()
speech = Speech()

if not camera.initialize():
    exit()

previous_state = None

while True:

    success, frame = camera.capture_frame()

    if not success:
        break

    detections = detector.detect(frame)

    current_state = SemanticState(detections)

    if previous_state is not None:
        changes = change_detector.compare(
            previous_state,
            current_state
        )
        score = scorer.score(changes)

        # print("Changes:", changes)
        # print("Change Score:", score)

        if scorer.is_significant(score):
            message = message_generator.generate(changes)
            print("EVENT:", message)

            speech.speak(message)

    previous_state = current_state
    # print("Semantic State:", current_state.get_objects())
    
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        label = detection["class"]
        confidence = detection["confidence"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    processed_frame = processor.process(frame)

    # If processed image is grayscale, convert it back to BGR
    if len(processed_frame.shape) == 2:
        processed_frame = cv2.cvtColor(
            processed_frame,
            cv2.COLOR_GRAY2BGR
        )

    cv2.putText(
        frame,
        "Original",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        processed_frame,
        "Processed",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    print("Original :", frame.shape)
    print("Processed:", processed_frame.shape)

    combined = cv2.hconcat([frame, processed_frame])

    cv2.imshow(WINDOW_NAME, combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
cv2.destroyAllWindows()