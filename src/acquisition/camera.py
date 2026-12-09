import cv2

from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_FPS
)


class Camera:
    """
    Camera module for VAVIS.

    Responsibilities:
    - Initialize the camera
    - Capture frames
    - Release camera resources
    """

    def __init__(self):
        self.camera_index = CAMERA_INDEX
        self.frame_width = FRAME_WIDTH
        self.frame_height = FRAME_HEIGHT
        self.fps = CAMERA_FPS

        self.cap = None

    def initialize(self):
        """
        Initializes the camera and applies the configured settings.

        Returns:
            bool: True if initialization succeeded, False otherwise.
        """

        # Try configured camera index first, then fallback to other indices (0, 1, 2)
        indices_to_try = [self.camera_index] + [i for i in range(4) if i != self.camera_index]
        opened = False
        for idx in indices_to_try:
            # Prefer DirectShow on Windows for physical webcam capture
            self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(idx)

            if self.cap.isOpened():
                self.camera_index = idx
                opened = True
                break

        if not opened:
            print(f"[ERROR] Unable to open camera on tested indices: {indices_to_try}")
            return False

        # Apply camera settings
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"[INFO] Resolution : {int(actual_width)}x{int(actual_height)}")
        print(f"[INFO] FPS        : {actual_fps:.2f}")

        return True

    def capture_frame(self):
        """
        Captures a single frame from the camera.

        Returns:
            (success, frame)
            success -> bool
            frame   -> numpy.ndarray or None
        """

        if self.cap is None:
            print("[ERROR] Camera has not been initialized.")
            return False, None

        success, frame = self.cap.read()

        if not success:
            print("[ERROR] Failed to capture frame.")
            return False, None

        return True, frame

    def release(self):
        """
        Releases camera resources.
        """

        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("[INFO] Camera released.")

    def is_open(self):
        """
        Checks whether the camera is currently open.

        Returns:
            bool
        """

        return self.cap is not None and self.cap.isOpened()