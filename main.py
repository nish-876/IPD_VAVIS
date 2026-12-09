"""
VAVIS: Visual Assistant for Visually Impaired Students
Asynchronous Multi-Threaded Architecture Orchestrator.

Decouples processing across specialized concurrent worker threads:
- Thread 1: Perception & Depth Fusion Thread (Camera capture, Optical Flow User Motion, YOLOv11 + ByteTrack, 3D metric coordinate estimation)
- Thread 2: Central In-Memory Shared State Store (Thread-safe state hub)
- Thread 3: Voice & Intent Listener Thread (Continuous offline audio recognition)
- Thread 4: Hazard Evaluation & Priority Scoring Thread (4-Factor threat scoring + motion-aware cognitive load policy)
- Thread 5: Spatial Memory & Navigation Worker (Knowledge Graph, Dijkstra routing, corridor geometry, voice commands)
- Thread 6: Priority Audio Speech Dispatcher (SpeechManager with Priority 1 hazard preemption)
- Main Thread: Real-time OpenCV HUD Dashboard & User Control Loop
"""

import sys
import os
import time
import queue
import threading
from typing import Optional, List, Dict, Tuple, Any
import cv2
import numpy as np

from config import (
    WINDOW_NAME,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    SystemMode,
    NavigationSubMode,
    PRIORITY_EMERGENCY,
    PRIORITY_NAVIGATION,
    PRIORITY_GENERAL,
    USER_MOTION_FLOW_THRESHOLD,
    USER_MOTION_WINDOW_SIZE,
    CONFIRMATION_FRAMES
)

from src.acquisition.camera import Camera
from src.preprocessing.preprocess import Preprocessor
from src.perception.object_detection import ObjectDetector
from src.perception.depth_estimation import DepthEstimator
from src.temporal.state import SharedStateStore, TrackedObjectState
from src.temporal.change_detection import ChangeDetector, EventType
from src.decision.event_scoring import EventScorer
from src.decision.event_message import EventMessage
from src.communication.speech import SpeechManager
from src.communication.listener import VoiceCommandListener, CommandIntent
from src.memory.memory_manager import VisualMemoryManager
from src.navigation.blueprint_graph import BlueprintGraph
from src.navigation.freeform_nav import FreeformNavigator
from src.utils.logger import TelemetryLogger


class VAVISApp:
    """
    Main orchestrator managing thread lifecycle, inter-thread synchronization,
    and the user-facing HUD.
    """

    def __init__(self):
        print("[VAVIS] Initializing multi-agent spatial assistant...")

        # Core Components
        self.camera = Camera()
        self.preprocessor = Preprocessor()
        self.detector = ObjectDetector()
        self.depth_estimator = DepthEstimator()
        self.state_store = SharedStateStore()
        self.change_detector = ChangeDetector()
        self.scorer = EventScorer()
        self.message_generator = EventMessage()
        self.speech = SpeechManager()
        self.telemetry_logger = TelemetryLogger()

        # Navigation & Memory Engines
        self.blueprint_graph = BlueprintGraph()
        self.freeform_nav = FreeformNavigator()
        self.memory_manager = VisualMemoryManager(embedder=self.detector)
        self.state_store.knowledge_graph = self.memory_manager.knowledge_graph

        # Audio Listener
        self.listener = VoiceCommandListener(speech_manager=self.speech)

        # Thread Synchronization
        self.is_running = threading.Event()
        self.is_running.set()

        self.frame_lock = threading.Lock()
        self.current_raw_frame = None
        self.current_processed_frame = None
        self.last_status_banner = "System Initializing..."
        self.fps = 0.0

        # Flow tracking for user walking detection
        self.prev_flow_gray = None
        self.flow_history = []

        # Thread handles
        self.threads = []

    def start(self):
        """Initializes hardware and spawns worker threads."""
        if not self.camera.initialize():
            print("[VAVIS Error] Failed to initialize camera hardware.")
            return False

        # Start Thread 3: Voice Command Listener
        self.listener.start_listening_background()

        # Start Thread 1: Perception & Depth Fusion
        t_perception = threading.Thread(target=self._perception_worker, name="PerceptionWorker", daemon=True)
        t_perception.start()
        self.threads.append(t_perception)

        # Start Thread 4: Hazard Evaluation & Priority Scoring
        t_hazard = threading.Thread(target=self._hazard_evaluation_worker, name="HazardWorker", daemon=True)
        t_hazard.start()
        self.threads.append(t_hazard)

        # Start Thread 5: Spatial Memory & Navigation
        t_memory_nav = threading.Thread(target=self._memory_and_nav_worker, name="MemoryNavWorker", daemon=True)
        t_memory_nav.start()
        self.threads.append(t_memory_nav)

        self.last_status_banner = "System Ready - Background Assist"
        self.state_store.set_mode(SystemMode.BACKGROUND_ASSIST)
        self.speech.say("VAVIS spatial assistant is active.", priority=PRIORITY_NAVIGATION)

        print("[VAVIS] All worker threads operational.")
        print("[VAVIS] Operational modes: BACKGROUND_ASSIST, NAVIGATION, CLASSROOM_EXPLORATION, TEXT_READER, DORMANT")
        print("[VAVIS] Voice commands: 'Wake up', 'Navigate to Room 302', 'Hallway mode', 'Where is my bottle', etc.")
        print("[VAVIS] Keys: 'q' Quit | 'm' Cycle Mode | 'n' Sub-Mode | 'r' Remember Object | 'f' Remember Person | 'w' Wake/Sleep")

        return True

    # -------------------------------------------------------------------------
    # Thread 1: Perception & Depth Fusion Worker
    # -------------------------------------------------------------------------
    def _perception_worker(self):
        """
        Continuously captures frames, computes user ego-motion via optical flow,
        runs YOLOv11 + ByteTrack, projects 3D coordinates, and updates the Shared State Store.
        """
        frame_counter = 0
        fps_timer = time.time()

        while self.is_running.is_set():
            success, frame = self.camera.capture_frame()
            if not success or frame is None:
                time.sleep(0.01)
                continue

            now = time.time()
            frame_counter += 1
            if frame_counter % 15 == 0:
                elapsed = now - fps_timer
                if elapsed > 0:
                    self.fps = 15.0 / elapsed
                fps_timer = now

            # 1. User Ego-Motion Estimation via Optical Flow
            gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
            if self.prev_flow_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    self.prev_flow_gray, gray_small, None,
                    pyr_scale=0.5, levels=2, winsize=11, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mean_mag = float(np.mean(mag))
                self.flow_history.append(mean_mag)
                if len(self.flow_history) > USER_MOTION_WINDOW_SIZE:
                    self.flow_history.pop(0)

                avg_flow = sum(self.flow_history) / len(self.flow_history)
                is_walking = avg_flow >= USER_MOTION_FLOW_THRESHOLD
                self.state_store.set_user_motion(is_walking, avg_flow)

            self.prev_flow_gray = gray_small

            # 2. YOLO Object Detection & ByteTrack Persistence
            try:
                detections = self.detector.detect_and_track(frame)
            except Exception as e:
                detections = []

            # 3. Augment with Monocular 3D Coordinates (X, Y, Z) and Closing Velocity (dZ/dt)
            for det in detections:
                bbox = det.get("bbox")
                cls_name = det.get("class", "object")
                tid = det.get("track_id")

                x_m, y_m, z_m = self.depth_estimator.estimate_3d_coordinates(bbox, cls_name)
                det["x_m"] = x_m
                det["y_m"] = y_m
                det["z_m"] = z_m

                if tid is not None:
                    v_z = self.depth_estimator.update_velocity(tid, z_m, now)
                    det["velocity_z"] = v_z

            # 4. Update Central Thread-Safe Shared State Store
            self.state_store.update(detections, timestamp=now)
            confirmed = self.state_store.get_confirmed_objects()

            # 5. Face & Appearance Identification for Confirmed Persons
            self.memory_manager.identify_confirmed_people(confirmed, current_frame=frame)

            # 6. Preprocessing for UI feed
            proc_frame = self.preprocessor.process(frame.copy())
            if len(proc_frame.shape) == 2:
                proc_frame = cv2.cvtColor(proc_frame, cv2.COLOR_GRAY2BGR)

            # 7. Update Thread-Safe Frame Container
            with self.frame_lock:
                self.current_raw_frame = frame.copy()
                self.current_processed_frame = proc_frame

            # Throttle perception loop to ~30 FPS to conserve CPU/GPU
            time.sleep(0.005)

    # -------------------------------------------------------------------------
    # Thread 4: Hazard Evaluation & Priority Scoring Worker
    # -------------------------------------------------------------------------
    def _hazard_evaluation_worker(self):
        """
        Continuously detects temporal scene events, applies the 4-factor threat equation,
        filters non-urgent events using the motion-aware cognitive load policy,
        and submits auditory alerts with Priority 1 hazard preemption.
        """
        frame_id = 0

        while self.is_running.is_set():
            time.sleep(0.04)  # ~25 Hz evaluation cycle
            now = time.time()
            frame_id += 1

            mode = self.state_store.get_mode()
            if mode == SystemMode.DORMANT:
                continue

            events = self.change_detector.detect_changes(self.state_store, timestamp=now)
            user_motion = self.state_store.get_user_motion()
            is_walking = user_motion.get("is_walking", False)

            for event in events:
                # Retrieve current 3D position and velocity from State Store
                obj_state = self.state_store.objects.get(event.track_id)
                z_m = getattr(obj_state, "z_m", 2.0) if obj_state else 2.0
                v_z = getattr(obj_state, "velocity_z", 0.0) if obj_state else 0.0

                # Compute 4-Factor Threat Score
                threat_score = self.scorer.compute_threat_score(
                    class_name=event.class_name,
                    z_meters=z_m,
                    velocity_z=v_z,
                    position=event.position
                )

                # Motion-Aware Cognitive Load Filtering
                if not self.scorer.is_significant(event, user_motion=user_motion):
                    continue

                # Format accessibility notification
                msg = self.message_generator.format_event(event)
                event.message = msg

                # Priority Arbitration:
                # Priority 1 (Emergency Preemption): Obstacles closing in rapidly or imminent collisions (<1.4m)
                # Priority 3 (General Accessibility): Standard state transitions & observations
                is_emergency = (
                    (event.event_type == EventType.OBJECT_APPROACHING and z_m < 1.8) or
                    (threat_score >= 6.5) or
                    (v_z < -1.0 and z_m < 2.5)
                )

                if is_emergency:
                    event.priority = PRIORITY_EMERGENCY
                    alert_msg = f"Caution, {msg}" if not msg.lower().startswith("caution") else msg
                    self.speech.say(alert_msg, priority=PRIORITY_EMERGENCY)
                    self.last_status_banner = f"[HAZARD P1] {alert_msg}"
                else:
                    event.priority = PRIORITY_GENERAL
                    queued = self.speech.submit_event(event, msg)
                    self.last_status_banner = f"[EVENT P3] {msg}"

                # Telemetry logging
                self.telemetry_logger.log_event(
                    frame_id=frame_id,
                    event=event,
                    change_score=threat_score,
                    spoken=True,
                    queue_size=self.speech.get_queue_size()
                )

    # -------------------------------------------------------------------------
    # Thread 5: Spatial Memory & Navigation Worker
    # -------------------------------------------------------------------------
    def _memory_and_nav_worker(self):
        """
        Maintains Spatial Knowledge Graph G = (V, E), coordinates voice intents,
        and provides turn-by-turn Dijkstra and hallway geometry navigation.
        """
        last_kg_update = 0.0
        last_corridor_check = 0.0

        while self.is_running.is_set():
            time.sleep(0.05)  # 20 Hz
            now = time.time()
            confirmed = self.state_store.get_confirmed_objects()

            # 1. Update Spatial Knowledge Graph periodically (~1 Hz)
            if now - last_kg_update >= 1.0:
                self.memory_manager.knowledge_graph.build_from_tracks(confirmed, current_timestamp=now)
                last_kg_update = now

            # 2. Process Voice Commands & Intent Matrix
            intent, target, raw_text = self.listener.poll_command()
            if intent and intent != CommandIntent.UNKNOWN:
                self._handle_voice_intent(intent, target, raw_text, confirmed)

            # 3. Freeform Hallway Navigation Guidance (if in NAVIGATION -> FREEFORM mode)
            mode = self.state_store.get_mode()
            submode = self.state_store.get_nav_submode()

            if mode == SystemMode.NAVIGATION and submode == NavigationSubMode.FREEFORM:
                if now - last_corridor_check >= 4.0:
                    last_corridor_check = now
                    frame_copy = None
                    with self.frame_lock:
                        if self.current_raw_frame is not None:
                            frame_copy = self.current_raw_frame.copy()

                    if frame_copy is not None:
                        analysis = self.freeform_nav.analyze_frame_geometry(frame_copy)
                        obs = self.freeform_nav.generate_observation(analysis)
                        if obs:
                            self.speech.say(obs, priority=PRIORITY_NAVIGATION)
                            self.last_status_banner = f"[NAV FREEFORM] {obs}"

    def _handle_voice_intent(self, intent: str, target: Optional[str], raw_text: str, confirmed: list):
        """Executes voice intents and updates system states."""
        frame_copy = None
        with self.frame_lock:
            if self.current_raw_frame is not None:
                frame_copy = self.current_raw_frame.copy()

        # System Wake
        if intent == CommandIntent.SYSTEM_WAKE:
            self.state_store.set_mode(SystemMode.BACKGROUND_ASSIST)
            resp = "VAVIS is awake and monitoring your environment."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MODE] {resp}"

        # System Sleep
        elif intent == CommandIntent.SYSTEM_SLEEP:
            self.state_store.set_mode(SystemMode.DORMANT)
            resp = "VAVIS entering sleep mode."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MODE] {resp}"

        # Mode: Background Assist
        elif intent == CommandIntent.MODE_BACKGROUND_ASSIST:
            self.state_store.set_mode(SystemMode.BACKGROUND_ASSIST)
            resp = "Background assist mode active."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MODE] {resp}"

        # Mode: General Navigation
        elif intent == CommandIntent.MODE_NAVIGATION:
            self.state_store.set_mode(SystemMode.NAVIGATION)
            resp = "Navigation mode active. Say 'Navigate to Room 302' or 'Start freeform navigation'."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MODE] {resp}"

        # Mode: Destination Navigation (Dijkstra Shortest Path)
        elif intent == CommandIntent.MODE_DESTINATION_NAV and target:
            self.state_store.set_mode(SystemMode.NAVIGATION)
            self.state_store.set_nav_submode(NavigationSubMode.DESTINATION, destination=target)

            success, instructions, dist = self.blueprint_graph.plan_route(target)
            if success:
                # Speak first 2 instructions
                first_turn = " ".join(instructions[:2])
                self.speech.say(first_turn, priority=PRIORITY_NAVIGATION)
                self.last_status_banner = f"[NAV DEST] {first_turn}"
            else:
                self.speech.say(instructions[0], priority=PRIORITY_NAVIGATION)
                self.last_status_banner = f"[NAV DEST] {instructions[0]}"

        # Mode: Freeform Corridor Navigation
        elif intent == CommandIntent.MODE_FREEFORM_NAV:
            self.state_store.set_mode(SystemMode.NAVIGATION)
            self.state_store.set_nav_submode(NavigationSubMode.FREEFORM)
            resp = "Freeform hallway navigation active. Analyzing corridor layout and doorways."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[NAV] {resp}"

        # Mode: Classroom Exploration Mode
        elif intent == CommandIntent.MODE_CLASSROOM:
            self.state_store.set_mode(SystemMode.CLASSROOM_EXPLORATION)
            summary = self.memory_manager.knowledge_graph.get_scene_summary()
            resp = f"Classroom mode. {summary}"
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[CLASSROOM] {summary}"

        # Mode: Text Reader Mode
        elif intent == CommandIntent.MODE_TEXT_READER:
            self.state_store.set_mode(SystemMode.TEXT_READER)
            resp = "Text reader mode active. Direct camera at board or document."
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[TEXT] {resp}"

        # Memory: Remember Named Entity / Person
        elif intent == CommandIntent.REMEMBER_NAMED and target:
            resp = self.memory_manager.remember_named_entity(
                target_type="person",
                custom_name=target,
                confirmed_objects=confirmed,
                current_frame=frame_copy,
                all_objects=self.state_store.get_all_objects()
            )
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MEMORY] {resp}"

        # Memory: Remember Generic Object
        elif intent == CommandIntent.REMEMBER_GENERIC and target:
            resp = self.memory_manager.remember_object(target, confirmed, current_frame=frame_copy)
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[MEMORY] {resp}"

        # Memory: Recall Entity or Object
        elif intent == CommandIntent.RECALL_ENTITY and target:
            resp = self.memory_manager.recall_object(target, confirmed)
            self.speech.say(resp, priority=PRIORITY_NAVIGATION)
            self.last_status_banner = f"[RECALL] {resp}"

    # -------------------------------------------------------------------------
    # Main Thread: OpenCV HUD Dashboard & User Control Loop
    # -------------------------------------------------------------------------
    def run_ui_loop(self):
        """Renders live visual overlay and processes keyboard interaction."""
        try:
            while self.is_running.is_set():
                frame = None
                proc_frame = None

                with self.frame_lock:
                    if self.current_raw_frame is not None:
                        frame = self.current_raw_frame.copy()
                        proc_frame = self.current_processed_frame.copy() if self.current_processed_frame is not None else None

                if frame is None:
                    time.sleep(0.02)
                    continue

                h, w = frame.shape[:2]
                confirmed_objects = self.state_store.get_confirmed_objects()
                confirmed_ids = {obj.track_id for obj in confirmed_objects}
                mode = self.state_store.get_mode()
                submode = self.state_store.get_nav_submode()
                user_motion = self.state_store.get_user_motion()
                is_walking = user_motion.get("is_walking", False)
                flow_mag = user_motion.get("flow_magnitude", 0.0)

                # Draw Spatial Thirds Guide Lines
                cv2.line(frame, (int(w / 3), 0), (int(w / 3), h), (80, 80, 80), 1)
                cv2.line(frame, (int(2 * w / 3), 0), (int(2 * w / 3), h), (80, 80, 80), 1)
                cv2.putText(frame, "LEFT", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)
                cv2.putText(frame, "CENTER", (int(w / 3) + 20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)
                cv2.putText(frame, "RIGHT", (int(2 * w / 3) + 20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)

                # Draw 3D Bounding Boxes & Distance Vectors
                for obj in self.state_store.get_all_objects():
                    if obj.is_lost():
                        continue

                    x1, y1, x2, y2 = obj.bbox
                    is_conf = (obj.track_id in confirmed_ids)
                    person_name = getattr(obj, "person_name", None)
                    z_m = getattr(obj, "z_m", 2.0)
                    v_z = getattr(obj, "velocity_z", 0.0)

                    # Dynamic color coding:
                    # - Magenta: Named Recognized Person
                    # - Red: Emergency Imminent Hazard (<1.5m or high closing velocity)
                    # - Green: Confirmed Track
                    # - Yellow: Pending Track
                    if person_name:
                        color = (255, 0, 255)
                        tag = f"#{obj.track_id} {person_name} | {z_m:.1f}m"
                    elif z_m < 1.4 or (v_z < -0.8 and z_m < 2.2):
                        color = (0, 0, 255)  # Red alert
                        tag = f"#{obj.track_id} {obj.class_name} [{z_m:.1f}m, vz:{v_z:+.1f}]"
                    elif is_conf:
                        color = (0, 255, 0)
                        tag = f"#{obj.track_id} {obj.class_name} | {z_m:.1f}m"
                    else:
                        color = (255, 255, 0)
                        tag = f"#{obj.track_id} {obj.class_name} (pending)"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Badge label
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    badge_y = max(0, y1 - th - 6)
                    cv2.rectangle(frame, (x1, badge_y), (x1 + tw + 6, y1), color, -1)
                    cv2.putText(frame, tag, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

                # Top HUD Banner
                hud = frame.copy()
                cv2.rectangle(hud, (0, 0), (w, 70), (15, 15, 15), -1)
                cv2.addWeighted(hud, 0.70, frame, 0.30, 0, frame)

                # Row 1: System Mode & Motion Profile
                motion_str = f"WALKING (flow:{flow_mag:.1f})" if is_walking else "STATIONARY"
                motion_col = (0, 165, 255) if is_walking else (0, 255, 128)

                mode_disp = mode.value
                if mode == SystemMode.NAVIGATION:
                    mode_disp += f" ({submode.value})"

                cv2.putText(frame, f"MODE: {mode_disp}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.putText(frame, f"Ego-Motion: {motion_str}", (w - 240, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, motion_col, 1)

                # Row 2: Status & Telemetry
                cv2.putText(frame, f"FPS: {self.fps:.1f} | Active: {len(confirmed_ids)} | People: {len(self.memory_manager.known_people)}",
                            (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                cv2.putText(frame, f"Event: {self.last_status_banner[:60]}",
                            (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                # Dual feed display
                if proc_frame is None:
                    proc_frame = np.zeros_like(frame)

                cv2.putText(frame, "RGB CAMERA FEED", (12, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.putText(proc_frame, "PREPROCESSED FEED", (12, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

                combined = cv2.hconcat([frame, proc_frame])
                cv2.imshow(WINDOW_NAME, combined)

                # Keyboard Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[VAVIS] 'q' pressed. Shutting down...")
                    break
                elif key == ord('m'):
                    self._cycle_mode()
                elif key == ord('n'):
                    self._toggle_nav_submode()
                elif key == ord('w'):
                    self._toggle_wake_sleep()
                elif key == ord('r'):
                    resp = self.memory_manager.remember_object("this", confirmed_objects, current_frame=frame)
                    self.speech.say(resp, priority=PRIORITY_NAVIGATION)
                    self.last_status_banner = f"[MEMORY] {resp}"
                elif key == ord('f'):
                    resp = self.memory_manager.remember_person("XYZ", confirmed_objects, current_frame=frame, all_objects=self.state_store.get_all_objects())
                    self.speech.say(resp, priority=PRIORITY_NAVIGATION)
                    self.last_status_banner = f"[MEMORY] {resp}"
                elif key == ord('s'):
                    summary = self.memory_manager.knowledge_graph.get_scene_summary()
                    self.speech.say(summary, priority=PRIORITY_NAVIGATION)
                    self.last_status_banner = f"[SCENE] {summary}"

        finally:
            self.stop()

    def _cycle_mode(self):
        modes = [
            SystemMode.BACKGROUND_ASSIST,
            SystemMode.NAVIGATION,
            SystemMode.CLASSROOM_EXPLORATION,
            SystemMode.TEXT_READER
        ]
        curr = self.state_store.get_mode()
        idx = modes.index(curr) if curr in modes else 0
        new_mode = modes[(idx + 1) % len(modes)]
        self.state_store.set_mode(new_mode)
        resp = f"Switched to {new_mode.value} mode."
        self.speech.say(resp, priority=PRIORITY_NAVIGATION)
        self.last_status_banner = f"[MODE] {resp}"

    def _toggle_nav_submode(self):
        curr = self.state_store.get_nav_submode()
        new_sub = NavigationSubMode.FREEFORM if curr == NavigationSubMode.DESTINATION else NavigationSubMode.DESTINATION
        self.state_store.set_nav_submode(new_sub)
        resp = f"Navigation submode: {new_sub.value}."
        self.speech.say(resp, priority=PRIORITY_NAVIGATION)
        self.last_status_banner = f"[NAV] {resp}"

    def _toggle_wake_sleep(self):
        if self.state_store.get_mode() == SystemMode.DORMANT:
            self.state_store.set_mode(SystemMode.BACKGROUND_ASSIST)
            resp = "VAVIS awake."
        else:
            self.state_store.set_mode(SystemMode.DORMANT)
            resp = "VAVIS asleep."
        self.speech.say(resp, priority=PRIORITY_NAVIGATION)
        self.last_status_banner = f"[MODE] {resp}"

    def stop(self):
        """Performs clean shutdown across all worker threads and resources."""
        print("[VAVIS] Stopping all worker threads...")
        self.is_running.clear()

        self.listener.stop()
        self.speech.stop()
        self.telemetry_logger.close()
        self.camera.release()
        cv2.destroyAllWindows()
        print("[VAVIS] Assistant shutdown cleanly.")


if __name__ == "__main__":
    app = VAVISApp()
    if app.start():
        app.run_ui_loop()
