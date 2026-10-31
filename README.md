# VAVIS

VAVIS (Visual Assistant for Visually Impaired Students) is a Python-based assistive computer vision system designed to monitor a live camera feed, detect objects, track them over time, and produce contextual voice alerts for significant visual events.

The project is built around a real-time perception pipeline that combines:

- live camera acquisition
- frame preprocessing
- YOLO-based object detection and tracking
- temporal state tracking and confirmation logic
- semantic event detection
- event prioritization and natural-language message generation
- text-to-speech output
- telemetry logging for evaluation and debugging

## Project overview

VAVIS is intended to help users understand changes in their environment by announcing important events such as:

- an object appearing in the scene
- an object disappearing from view
- movement of a detected object
- an object approaching or moving away
- important events in the left, center, or right field of view

The system is designed to be practical and assistive rather than just a visual detector: it focuses on stable tracking, event significance, and meaningful spoken feedback.

## Repository structure

```text
IPD_VAVIS/
├── config.py
├── main.py
├── requirements.txt
├── yolo11n.pt
├── README.md
├── src/
│   ├── acquisition/
│   │   └── camera.py
│   ├── communication/
│   │   └── speech.py
│   ├── decision/
│   │   ├── event_message.py
│   │   └── event_scoring.py
│   ├── perception/
│   │   └── object_detection.py
│   ├── preprocessing/
│   │   └── preprocess.py
│   ├── temporal/
│   │   ├── change_detection.py
│   │   └── state.py
│   └── utils/
│       ├── __init__.py
│       └── logger.py
├── tests/
│   └── test_temporal_pipeline.py
└── logs/
```

## Module summary

### 1. Acquisition

`src/acquisition/camera.py`

Handles webcam initialization and live frame capture using OpenCV.

Responsibilities:
- open camera device
- configure frame size and FPS
- capture frames continuously
- release the camera cleanly on shutdown

### 2. Preprocessing

`src/preprocessing/preprocess.py`

Applies image preprocessing steps before detection to improve consistency and visibility.

Included operations:
- resize
- grayscale conversion
- histogram equalization
- optional Gaussian blur
- normalization

### 3. Perception

`src/perception/object_detection.py`

Uses Ultralytics YOLO for object detection and tracking.

Responsibilities:
- load the YOLO model
- detect objects in each frame
- maintain persistent track IDs with ByteTrack
- return structured detections with bounding boxes and confidence values

### 4. Temporal state tracking

`src/temporal/state.py`

Maintains object state across multiple frames.

Key capabilities:
- confirmation after repeated detections
- loss detection after consecutive missing frames
- spatial position classification (`left`, `center`, `right`)
- bounding box area tracking
- proximity analysis for approach and retreat motion
- track persistence and cleanup

### 5. Change detection

`src/temporal/change_detection.py`

Transforms tracked object states into semantic scene events.

Detected event types include:
- object appeared
- object disappeared
- object moved
- object approaching
- object moving away

Each event is packaged as a structured `SceneEvent` with priority, confidence, and TTL expiration metadata.

### 6. Decision and message formatting

`src/decision/event_scoring.py`
`src/decision/event_message.py`

Scores event significance and turns technical events into user-friendly spoken messages.

Examples:
- `person detected in front of you.`
- `chair detected on your left.`
- `Caution, bottle approaching directly ahead.`

### 7. Speech output

`src/communication/speech.py`

Manages prioritized, non-blocking text-to-speech output.

Features:
- priority-based queue ordering
- cooldown suppression to avoid repeated alerts
- TTL expiration for stale messages
- cancellation for obsolete events
- native Windows speech support with fallback execution

### 8. Logging and telemetry

`src/utils/logger.py`

Records structured telemetry about frame activity and events for analysis and debugging.

Logs include:
- timestamp
- frame ID
- track ID
- class name
- confidence
- event type
- priority
- change score
- whether it was spoken
- queue size

## Runtime flow

The application pipeline is orchestrated in `main.py`:

1. Capture a video frame
2. Preprocess the image
3. Detect and track objects with YOLO
4. Update temporal state
5. Detect scene changes
6. Score and filter events
7. Format natural-language messages
8. Queue and speak the message
9. Overlay detection and HUD on the live display
10. Log the event

## Configuration

Most runtime behavior is configured in `config.py`, including:

- camera index and resolution
- YOLO model path and confidence threshold
- tracker settings
- confirmation and disappearance thresholds
- event priorities
- event TTL and cooldown values
- speech output enablement
- telemetry logging settings

## Testing

The repository includes a temporal pipeline test suite in:

- `tests/test_temporal_pipeline.py`

These tests validate the logic that governs event transitions and object persistence over time.

## Branches

This repository currently contains two main branches:

- `main` — the stable/merged project branch
- `feat/temporal-pipeline-enhancements` — the feature branch focused on temporal tracking, scoring, speech, and logging improvements

The feature branch was later merged into `main`, and the merge commit indicates the temporal pipeline and speech/event enhancements were integrated into the main project.

## Technologies used

- Python
- OpenCV
- Ultralytics YOLO
- ByteTrack
- Windows SAPI speech synthesis (where available)

## Notes

This project is positioned as an AI-powered visual assistant for accessibility and scene awareness. It is designed to provide users with meaningful, timely spoken updates about objects and changes in their environment, especially in real-time camera-driven scenarios.

## License

No explicit license file was found in the repository. If this project is intended for public reuse, a license should be added before distribution.

## Future direction

Potential future improvements include:

- more robust object class customizations
- multilingual audio output
- better event suppression and context filtering
- tracking improvements in crowded scenes
- integration with a dashboard or analytics interface
- deployment as a real assistive application for end users

---

This README reflects the current architecture and design intent of the repository as implemented in the source code and branch structure.
