import cv2

from config import (
    PREPROCESSING_PIPELINE,
    RESIZE_DIMENSIONS,
    GAUSSIAN_KERNEL,
    GAUSSIAN_SIGMA
)


class Preprocessor:
    """
    Handles all image preprocessing operations for VAVIS.
    """

    def __init__(self):

        self.operations = {
            "resize": self.resize,
            "grayscale": self.grayscale,
            "gaussian_blur": self.gaussian_blur,
            "histogram_equalization": self.histogram_equalization,
            "normalize": self.normalize
        }

    def process(self, frame):
        """
        Executes the preprocessing pipeline defined in config.py.
        """

        processed_frame = frame

        for operation in PREPROCESSING_PIPELINE:

            if operation in self.operations:
                processed_frame = self.operations[operation](processed_frame)

            else:
                print(f"[WARNING] Unknown preprocessing step: {operation}")

        return processed_frame

    # --------------------------------------------------
    # Individual preprocessing operations
    # --------------------------------------------------

    def resize(self, frame):
        return cv2.resize(frame, RESIZE_DIMENSIONS)

    def grayscale(self, frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def gaussian_blur(self, frame):
        return cv2.GaussianBlur(
            frame,
            GAUSSIAN_KERNEL,
            GAUSSIAN_SIGMA
        )

    def histogram_equalization(self, frame):

        # Histogram Equalization only works on grayscale images

        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        return cv2.equalizeHist(frame)

    def normalize(self, frame):

        return cv2.normalize(
            frame,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX
        )