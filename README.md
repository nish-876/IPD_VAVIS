# VAVIS: Visual Assistant for Visually Impaired Students

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Perception-YOLOv11%20%2B%20ByteTrack-green.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-orange.svg)](https://pytorch.org/)
[![Vosk](https://img.shields.io/badge/Voice-Offline%20Vosk%20STT-red.svg)](https://alphacephei.com/vosk/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**VAVIS** is an offline, multi-agent assistive computer vision and spatial reasoning system engineered to empower visually impaired students in academic and indoor campus environments. 

By combining real-time monocular 3D depth estimation, topological spatial knowledge graphs, optical-flow ego-motion tracking, offline voice intent recognition, and prioritized speech arbitration, VAVIS eliminates cognitive fatigue, provides collision protection, and enables natural memory recall.

---

## Key Features

- **Asynchronous Multi-Threaded Engine**: Completely decouples camera capture, YOLOv11 inference, depth projection, voice recognition, hazard evaluation, and speech synthesis across 6 concurrent worker threads around a central thread-safe `SharedStateStore`.
- **True Monocular 3D Coordinates & Velocity**: Back-projects 2D bounding boxes into metric 3D space $(X, Y, Z\text{ in meters})$ and calculates closing relative velocities ($v_Z = \frac{dZ}{dt}\text{ m/s}$) to distinguish imminent collision hazards from receding objects.
- **4-Factor Threat Equation**: Computes hazard significance dynamically:
  $$\text{Threat Score} = \text{Base Risk} \times \frac{1}{\max(Z, 0.4)} \times \left(1 + \max(0, -v_Z) \times 1.5\right) \times \text{Sector Weight}$$
- **Motion-Aware Cognitive Load Policy**: Measures user walking vs. stationary state using optical flow displacement ($v_{\text{ego}}$). When the user is actively walking, static non-hazardous clutter (distant chairs, tables, bottles) is suppressed to prevent audio overload; when stationary, high-resolution environmental scanning is enabled.
- **Topological Spatial Knowledge Graph $G = (V, E)$**: Connects detected entities via directed spatial relations (`IS_ON`, `NEAR`, `SEATED_AT`, `LEFT_OF`, `RIGHT_OF`), enabling relational recall queries (*"Your bottle was last seen on the table, directly ahead"*).
- **Face & Appearance Memory**: Learns personal identities on the fly (*"Remember this person as Alex"*) using deep neural embeddings and color histograms to announce recognized individuals in subsequent encounters.
- **Dual-Engine Campus Navigation**:
  - **Sub-Mode 2A (Destination Nav)**: Uses Dijkstra's shortest-path algorithm on campus blueprint JSON graphs to provide turn-by-turn auditory directions.
  - **Sub-Mode 2B (Free-Form Hallway Nav)**: Extracts perspective corridor vanishing lines and rectangular doorway contours without requiring a pre-loaded map.
- **Classroom Layout Summarizer**: Synthesizes open paths, desk rows, and occupied seating into a concise educational room briefing.
- **Priority 1 Emergency Audio Preemption**: Safety-critical collision warnings immediately interrupt and purge lower-priority speech.
- **100% Offline & Private**: Runs completely on-device without cloud dependencies, using local YOLOv11 weights and offline Vosk speech recognition.

---

## Architecture

```mermaid
flowchart TD
    subgraph SENSORS["Perception & Voice Inputs"]
        CAM["Camera Feed (Webcam DirectShow)"] --> T1["Thread 1: Perception & Depth Fusion\n(YOLOv11 + ByteTrack + 3D Pinhole)"]
        MIC["Microphone (PyAudio)"] --> T3["Thread 3: Voice Command Listener\n(Vosk Offline STT Engine)"]
    end

    subgraph HUB["Thread 2: Central In-Memory Shared State Store"]
        SSS["SharedStateStore (RLock)\n• Confirmed 3D Tracks (X, Y, Z, v_Z)\n• User Ego-Motion (Optical Flow)\n• Mode: DORMANT / ASSIST / NAV / CLASSROOM"]
    end

    T1 -->|Publish Tracks & Motion| SSS
    T3 -->|Enqueue CommandIntent| T5

    subgraph REASONING["Decision & Spatial Intelligence"]
        SSS --> T4["Thread 4: Hazard Evaluation\n(4-Factor Threat Equation & Cognitive Load)"]
        SSS --> T5["Thread 5: Spatial Memory & Navigation\n• Knowledge Graph G = (V, E)\n• Dijkstra Blueprint Router\n• Corridor Geometry Engine"]
    end

    subgraph DISPATCH["Audio Priority Arbitration"]
        T4 -->|Priority 1: Emergency Collision| T6["Thread 6: SpeechManager\n(Priority 1 SAPI Preemption)"]
        T5 -->|Priority 2: Navigation & Memory| T6
        T4 -->|Priority 3: General Narration| T6
    end

    subgraph UI["Main Thread"]
        SSS --> HUD["OpenCV Dual HUD Dashboard\n(3D Metric Boxes, Ego-Motion, Controls)"]
    end
```

---

## Repository Structure

```plaintext
IPD_VAVIS/
├── config.py                     # Global configuration, 3D intrinsics, threat weights, modes
├── main.py                       # Asynchronous multi-threaded orchestrator and OpenCV HUD
├── requirements.txt              # Core Python dependencies
├── yolo11n.pt                    # YOLOv11 neural network weights
├── README.md                     # Project documentation
├── src/
│   ├── acquisition/
│   │   └── camera.py             # UVC webcam capture with DirectShow Windows support
│   ├── communication/
│   │   ├── listener.py           # Background PyAudio/Vosk 11-intent voice listener
│   │   └── speech.py             # Priority audio dispatcher with SAPI preemption
│   ├── decision/
│   │   ├── event_message.py      # Natural accessibility phrasing generator
│   │   └── event_scoring.py      # 4-factor threat equation & cognitive load policy
│   ├── memory/
│   │   ├── __init__.py           # Exports SpatialKnowledgeGraph and MemoryManager
│   │   ├── memory_manager.py     # Visual snapshot store & person identification
│   │   └── knowledge_graph.py    # Topological NetworkX spatial relation graph
│   ├── navigation/
│   │   ├── __init__.py           # Exports BlueprintGraph and FreeformNavigator
│   │   ├── blueprint_graph.py    # Dijkstra shortest-path blueprint router
│   │   ├── freeform_nav.py       # Hallway perspective & doorway geometry engine
│   │   └── data/
│   │       └── academic_blueprint.json # Campus building topological blueprint
│   ├── perception/
│   │   ├── depth_estimation.py   # Monocular 3D pinhole back-projection (X, Y, Z, v_Z)
│   │   └── object_detection.py   # YOLOv11 inference with ByteTrack persistence
│   ├── preprocessing/
│   │   └── preprocess.py         # Grayscale, CLAHE histogram equalization, resizing
│   ├── temporal/
│   │   ├── change_detection.py   # Hysteretic event trigger (appear, approach, depart)
│   │   └── state.py              # Thread-safe SharedStateStore and TrackedObjectState
│   └── utils/
│       └── logger.py             # Telemetry CSV logger for performance & audio events
├── tests/
│   ├── test_async_vavis_prototype.py  # 7-Part acceptance integration test suite
│   ├── test_memory_and_voice.py       # Visual memory, face recognition & voice syntax tests
│   └── test_temporal_pipeline.py      # Temporal state, hysteresis & disappearance tests
└── logs/
    └── memory_snapshots/         # Stored object & face image crops
```

---

## Installation & Setup

### 1. Prerequisites
- **Python**: Python 3.11, 3.12, or 3.13 (64-bit).
- **OS**: Windows 10/11, Ubuntu 20.04+, or macOS.
- **Hardware**: Standard USB or built-in webcam, microphone, and speakers/headphones.

### 2. Environment Setup

```powershell
# 1. Clone the repository & enter directory
git clone https://github.com/your-username/IPD_VAVIS.git
cd IPD_VAVIS

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.\venv\Scripts\activate.bat
# Linux / macOS:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

### 3. Offline Speech Model (Vosk)
VAVIS automatically downloads and caches the lightweight English Vosk model on first launch. If running in an air-gapped environment:
1. Download `vosk-model-small-en-us-0.15.zip` (~50 MB) from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models).
2. Extract the folder to `vosk-model/` in the root directory:
   ```plaintext
   IPD_VAVIS/
   └── vosk-model/
       ├── am/
       ├── graph/
       ├── ivector/
       └── README
   ```

---

## Running VAVIS

Start the multi-agent spatial assistant:

```powershell
python main.py
```

### HUD Dashboard Display
When running, VAVIS presents a side-by-side display:
- **Left Pane (RGB Camera Feed)**: Live feed annotated with 3D metric bounding boxes (`#[ID] [Label] [Z meters, vz m/s]`), spatial thirds markers (`LEFT | CENTER | RIGHT`), and recognized names.
- **Right Pane (Preprocessed Feed)**: Real-time equalized representation optimized for visual clarity.
- **Top Status Banner**: Displays the current operational mode, ego-motion state (`WALKING` vs `STATIONARY`), FPS, active tracks, and last auditory announcement.

---

## Voice Commands & Keyboard Controls

VAVIS features a multi-tier offline voice recognition matrix alongside keyboard hotkeys for instant operation:

| Category | Voice Command Phrase | Key | Action |
| :--- | :--- | :---: | :--- |
| **System Lifecycle** | *"Wake up"*, *"Start"*, *"Hey VAVIS"* | `w` | Wakes system from dormant state into background assist. |
| | *"Go to sleep"*, *"Deactivate"*, *"Sleep"* | `w` | Transitions system into low-power dormant sleep mode. |
| **Operational Modes** | *"Activate background assist"* | `m` | Switches to ambient safety obstacle monitoring. |
| | *"Activate navigation mode"* | `m` | Enters spatial navigation guidance mode. |
| | *"Classroom mode"*, *"Inspect scene"* | `s` | Announces structured layout of desks, chairs, and paths. |
| | *"Read this"*, *"Read board"*, *"Text mode"* | `m` | Activates text reader assistance. |
| **Destination Navigation** | *"Navigate to Room 302"*, *"Take me to Library"* | — | Solves Dijkstra shortest route and speaks turn-by-turn guidance. |
| **Freeform Navigation** | *"Start freeform navigation"*, *"Hallway mode"* | `n` | Map-free guidance alerting to corridor splits, turns, and doorways. |
| **Object Memory** | *"Remember my bottle"*, *"Save my keys"* | `r` | Saves 3D position, timestamp, and visual crop of the item. |
| | *"Where is my bottle?"*, *"Find my keys"* | — | Checks live camera feed first; falls back to Knowledge Graph history. |
| **Person Identity** | *"Remember this person as Alex"*, *"Call him John"*| `f` | Stores face embedding and recognizes the person in future views. |
| | *"Where is Alex?"* | — | Informs if Alex is currently in view or recalls their last known spot. |
| **Application Control**| — | `q` | Clean shutdown of all worker threads, camera, and audio. |

---

## Acceptance Testing & Verification

The repository includes a comprehensive test suite validating all functional requirements:

```powershell
# 1. Run the Full Prototype Acceptance Suite (All 7 Tests)
python tests/test_async_vavis_prototype.py
```
> **Validates**:
> - Metric 3D $(X, Y, Z)$ back-projection & $v_Z$ closing velocity.
> - Topological Spatial Knowledge Graph & relational query recall.
> - Campus blueprint Dijkstra shortest-path solver.
> - Freeform hallway perspective geometry and doorway detection.
> - 4-Factor hazard threat equation & cognitive load suppression.
> - Priority 1 safety preemption interrupting lower-priority speech.
> - 11-Intent voice syntax matrix parsing.

```powershell
# 2. Run Visual Memory & Face Recognition Tests
python tests/test_memory_and_voice.py

# 3. Run Temporal State & Change Detection Pipeline Tests
python tests/test_temporal_pipeline.py
```

---

## Configuration Reference

Key system settings can be customized in [`config.py`](file:///C:/IPD_VAVIS-main/config.py):

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `CAMERA_INDEX` | `0` | Camera device index (`0` for built-in laptop webcam; uses DirectShow). |
| `FRAME_WIDTH`, `FRAME_HEIGHT` | `640x480` | Video capture resolution. |
| `FOCAL_LENGTH_X`, `FOCAL_LENGTH_Y`| `580.0` | Pinhole focal length in pixels for 3D depth triangulation. |
| `USER_MOTION_FLOW_THRESHOLD` | `4.0` | Mean optical flow magnitude determining walking vs. stationary state. |
| `CONFIRMATION_FRAMES` ($N$) | `3` | Consecutive frames required to confirm an object track (anti-flicker). |
| `DISAPPEARANCE_FRAMES` ($M$) | `5` | Consecutive missing frames before confirming an object has disappeared. |
| `PRIORITY_EMERGENCY` | `1` | Priority level for immediate collision hazard preemption. |

---

## Team & Contribution

Developed as part of the **Visual Assistant for Visually Impaired Students (VAVIS)** initiative.

- **Author**: IPD VAVIS Development Team
- **License**: MIT License — open for academic and assistive research.

