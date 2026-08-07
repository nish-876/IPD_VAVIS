import cv2

from src.acquisition.camera import Camera
from src.preprocessing.preprocess import Preprocessor

from config import WINDOW_NAME

camera = Camera()
processor = Preprocessor()

if not camera.initialize():
    exit()
while True:

    success, frame = camera.capture_frame()

    if not success:
        break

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