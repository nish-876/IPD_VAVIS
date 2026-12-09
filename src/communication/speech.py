import subprocess
import threading
import queue
import time
from typing import Optional, Dict, Tuple
from config import EVENT_TTL_SECONDS, EVENT_COOLDOWN_SECONDS, TTS_ENABLED
from src.temporal.change_detection import SceneEvent, EventType


class SpeechManager:
    """
    Thread 6: Priority Audio Speech Dispatcher.
    Arbitrates multi-tier speech output:
    - Priority 1 (Highest): Emergency collision alerts & dynamic safety overrides (can pre-empt active speech).
    - Priority 2 (Medium): Step-by-step navigation directions and mode transitions.
    - Priority 3 (Lowest): General scene descriptions, classroom layout, and waypoint confirmations.
    """

    def __init__(
        self,
        ttl=EVENT_TTL_SECONDS,
        cooldown=EVENT_COOLDOWN_SECONDS,
        enabled=TTS_ENABLED,
        autostart_worker=True
    ):
        self.ttl = ttl
        self.cooldown = cooldown
        self.enabled = enabled

        # Priority queue entries: (-priority, entry_timestamp, event_id, message, track_id, expires_at, validity_flag, cooldown_key)
        self.priority_queue = queue.PriorityQueue()

        # Cooldown map: (class_name, event_type) -> last_spoken_time
        self.last_announced: Dict[Tuple[str, str], float] = {}

        # Active events registry for track cancellation
        self._active_events_by_track: Dict[int, list] = {}

        self.running = autostart_worker
        self.is_speaking = False
        self.current_priority = 0
        self.lock = threading.Lock()
        self.native_speaker = None

        # Statistics / Telemetry
        self.stats = {
            "spoken_count": 0,
            "expired_count": 0,
            "cancelled_count": 0,
            "suppressed_cooldown_count": 0,
            "preempted_count": 0
        }

        self.worker = None
        if autostart_worker:
            self.start_worker()

    def start_worker(self):
        self.running = True
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(
                target=self._speech_worker,
                daemon=True
            )
            self.worker.start()

    def submit_event(self, event: SceneEvent, message: str) -> bool:
        """
        Submits a structured SceneEvent to the priority audio queue.
        Enforces cooldowns and allows Priority 1 safety overrides to preempt lower priority speech.
        """
        if not self.enabled:
            return False

        now = time.time()
        cooldown_key = (event.class_name.lower(), event.event_type.lower())
        track_msg_key = (event.track_id, event.event_type.lower())

        # 1. Cooldown & Deduplication check (Critical events priority >= 9 bypass cooldown)
        with self.lock:
            last_class_time = self.last_announced.get(cooldown_key, 0.0)
            last_track_time = self.last_announced.get(track_msg_key, 0.0)

            # Drop repetitive events for same track or same class within cooldown period
            if event.priority < 9:
                if (now - last_track_time) < self.cooldown or (now - last_class_time) < self.cooldown:
                    self.stats["suppressed_cooldown_count"] += 1
                    return False

            # Mark timestamp immediately upon queueing so subsequent frames don't spam
            self.last_announced[cooldown_key] = now
            self.last_announced[track_msg_key] = now

        # 2. Priority 1 Safety Preemption
        # If this is an emergency alert (priority >= 9) and currently speaking lower priority (navigation/general),
        # interrupt and purge immediately!
        if event.priority >= 9 and self.is_speaking and self.current_priority < 9:
            self._interrupt_active_speech()

        expires_at = event.expires_at if event.expires_at > 0 else (now + self.ttl)
        validity_flag = [True]

        # Lowest number pops first in PriorityQueue: -priority ensures highest priority pops first
        queue_item = (-event.priority, now, event.event_id, message, event.track_id, expires_at, validity_flag, cooldown_key)

        with self.lock:
            if event.track_id is not None:
                if event.track_id not in self._active_events_by_track:
                    self._active_events_by_track[event.track_id] = []
                self._active_events_by_track[event.track_id].append(validity_flag)

        self.priority_queue.put(queue_item)
        return True

    def _interrupt_active_speech(self):
        """Immediately halts active TTS speech for incoming emergency safety overrides."""
        with self.lock:
            self.stats["preempted_count"] += 1
            print("[TTS ARBITRATION] Emergency Priority 1 preemption: Interrupting lower priority speech!", flush=True)

        if self.native_speaker is not None:
            try:
                # SVSFPurgeBeforeSpeak = 2: stops currently playing speech immediately
                self.native_speaker.Speak("", 2)
            except Exception:
                pass

    def cancel_events_for_track(self, track_id: int):
        with self.lock:
            if track_id in self._active_events_by_track:
                for validity_flag in self._active_events_by_track[track_id]:
                    validity_flag[0] = False
                del self._active_events_by_track[track_id]
                self.stats["cancelled_count"] += 1

    def speak(self, text: str, priority: int = 3):
        """
        Submits text string with specified priority.
        Priority 1 (Emergency) > Priority 2 (Navigation) > Priority 3 (General)
        """
        if not text or not self.enabled:
            return

        now = time.time()
        # Map 1-3 scale to internal priority if given small values
        internal_priority = 10 if priority == 1 else (6 if priority == 2 else 3)
        if priority > 3:
            internal_priority = priority

        if internal_priority >= 9 and self.is_speaking and self.current_priority < 9:
            self._interrupt_active_speech()

        validity_flag = [True]
        queue_item = (-internal_priority, now, f"msg_{now}", text, None, now + self.ttl, validity_flag, (text, "direct"))
        self.priority_queue.put(queue_item)

    def say(self, text: str, priority: int = 3):
        return self.speak(text, priority=priority)

    def _speech_worker(self):
        """
        Continuously processes audio queue items according to priority, TTL, and preemption.
        """
        try:
            import win32com.client
            import pythoncom
            pythoncom.CoInitialize()
            self.native_speaker = win32com.client.Dispatch("SAPI.SpVoice")
        except Exception:
            self.native_speaker = None

        while self.running:
            try:
                item = self.priority_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            neg_prio, enqueue_time, event_id, message, track_id, expires_at, validity_flag, cooldown_key = item
            priority = -neg_prio
            now = time.time()

            try:
                if not validity_flag[0]:
                    with self.lock:
                        self.stats["cancelled_count"] += 1
                    continue

                if now > expires_at:
                    with self.lock:
                        self.stats["expired_count"] += 1
                    continue

                self.is_speaking = True
                self.current_priority = priority
                print(f"[TTS] [Prio {priority}] Speaking: {message}", flush=True)

                if self.native_speaker is not None:
                    # Async speak: flag 1 (SVSFlagsAsync) allows preemption checks
                    self.native_speaker.Speak(str(message), 0)
                else:
                    command = [
                        "powershell",
                        "-Command",
                        (
                            "Add-Type -AssemblyName System.Speech; "
                            "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                            f"$speaker.Speak('{message}');"
                        )
                    ]
                    subprocess.run(command, capture_output=True)

                with self.lock:
                    self.last_announced[cooldown_key] = time.time()
                    self.stats["spoken_count"] += 1

            except Exception as e:
                print(f"[TTS Error] {e}", flush=True)
            finally:
                self.is_speaking = False
                self.current_priority = 0
                self.priority_queue.task_done()

    def get_queue_size(self) -> int:
        return self.priority_queue.qsize()

    def stop(self):
        self.running = False


# Backward compatibility alias
Speech = SpeechManager
