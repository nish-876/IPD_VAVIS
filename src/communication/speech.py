import subprocess
import threading
import queue
import time
from typing import Optional, Dict, Tuple
from config import EVENT_TTL_SECONDS, EVENT_COOLDOWN_SECONDS, TTS_ENABLED
from src.temporal.change_detection import SceneEvent, EventType


class SpeechManager:
    """
    Handles prioritized, non-blocking text-to-speech output with:
    - Priority-based scheduling (Critical > Important > Normal)
    - Sliding-window deduplication and per-event cooldown
    - Event TTL expiration (dropping stale alerts before speech)
    - Event cancellation / invalidation for transient tracks
    """

    def __init__(self, ttl=EVENT_TTL_SECONDS, cooldown=EVENT_COOLDOWN_SECONDS, enabled=TTS_ENABLED, autostart_worker=True):
        self.ttl = ttl
        self.cooldown = cooldown
        self.enabled = enabled

        # Priority queue entries: (-priority, entry_timestamp, event_id, event_or_text, track_id, expires_at, is_valid_ref)
        self.priority_queue = queue.PriorityQueue()

        # Cooldown map: (class_name, event_type) -> last_spoken_time
        self.last_announced: Dict[Tuple[str, str], float] = {}

        # Active events registry for cancellation: track_id -> set of event references
        self._active_events_by_track: Dict[int, list] = {}

        self.running = autostart_worker
        self.is_speaking = False
        self.lock = threading.Lock()

        # Statistics / Telemetry
        self.stats = {
            "spoken_count": 0,
            "expired_count": 0,
            "cancelled_count": 0,
            "suppressed_cooldown_count": 0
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
        Submits a structured SceneEvent to be considered for speech.
        Applies deduplication, cooldown check, and priority enqueueing.
        Returns True if queued, False if filtered out.
        """
        if not self.enabled:
            return False

        now = time.time()
        cooldown_key = (event.class_name.lower(), event.event_type.lower())

        # 1. Cooldown check (Critical events priority >= 9 bypass cooldown)
        with self.lock:
            last_time = self.last_announced.get(cooldown_key, 0.0)
            if event.priority < 9 and (now - last_time) < self.cooldown:
                self.stats["suppressed_cooldown_count"] += 1
                return False

        # 2. Package into priority queue item
        expires_at = event.expires_at if event.expires_at > 0 else (now + self.ttl)
        validity_flag = [True]  # mutable reference for cancellation

        # In Python PriorityQueue, lowest tuple values are popped first.
        # So we use -priority to pop highest priority first.
        queue_item = (-event.priority, now, event.event_id, message, event.track_id, expires_at, validity_flag, cooldown_key)

        with self.lock:
            if event.track_id is not None:
                if event.track_id not in self._active_events_by_track:
                    self._active_events_by_track[event.track_id] = []
                self._active_events_by_track[event.track_id].append(validity_flag)

        self.priority_queue.put(queue_item)
        return True

    def cancel_events_for_track(self, track_id: int):
        """
        Invalidates all pending queued events for a given track_id (e.g. if object rapidly disappears).
        """
        with self.lock:
            if track_id in self._active_events_by_track:
                for validity_flag in self._active_events_by_track[track_id]:
                    validity_flag[0] = False
                del self._active_events_by_track[track_id]
                self.stats["cancelled_count"] += 1

    def speak(self, text: str, priority: int = 3):
        """
        Legacy speak interface: queues a text string with specified priority.
        """
        if not text or not self.enabled:
            return

        now = time.time()
        validity_flag = [True]
        queue_item = (-priority, now, f"msg_{now}", text, None, now + self.ttl, validity_flag, (text, "direct"))
        self.priority_queue.put(queue_item)

    def _speech_worker(self):
        """
        Continuously processes speech requests according to priority, TTL, and validity.
        Uses native SAPI.SpVoice on Windows for instant, zero-latency speech output.
        """
        # Initialize native SAPI speaker if on Windows
        native_speaker = None
        try:
            import win32com.client
            import pythoncom
            pythoncom.CoInitialize()
            native_speaker = win32com.client.Dispatch("SAPI.SpVoice")
        except Exception:
            native_speaker = None

        while self.running:
            try:
                item = self.priority_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            neg_prio, enqueue_time, event_id, message, track_id, expires_at, validity_flag, cooldown_key = item
            priority = -neg_prio
            now = time.time()

            try:
                # 1. Cancellation check
                if not validity_flag[0]:
                    print(f"[TTS DROPPED] Cancelled event: {message}", flush=True)
                    with self.lock:
                        self.stats["cancelled_count"] += 1
                    continue

                # 2. Expiration (TTL) check
                if now > expires_at:
                    print(f"[TTS DROPPED] Expired (stale by {now - expires_at:.2f}s): {message}", flush=True)
                    with self.lock:
                        self.stats["expired_count"] += 1
                    continue

                # 3. Perform Speech Output
                self.is_speaking = True
                print(f"[TTS] [Prio {priority}] Speaking: {message}", flush=True)

                if native_speaker is not None:
                    # Native SAPI: 0ms startup lag
                    native_speaker.Speak(str(message))
                else:
                    # Fallback to PowerShell
                    command = [
                        "powershell",
                        "-Command",
                        (
                            "Add-Type -AssemblyName System.Speech; "
                            "$speaker = New-Object "
                            "System.Speech.Synthesis.SpeechSynthesizer; "
                            f"$speaker.Speak('{message}');"
                        )
                    ]
                    subprocess.run(command, capture_output=True)

                with self.lock:
                    self.last_announced[cooldown_key] = time.time()
                    self.stats["spoken_count"] += 1

                print("[TTS] Finished", flush=True)

            except Exception as e:
                print(f"[TTS Error] {e}", flush=True)
            finally:
                self.is_speaking = False
                self.priority_queue.task_done()


    def get_queue_size(self) -> int:
        return self.priority_queue.qsize()

    def stop(self):
        self.running = False


# Backward compatibility alias
Speech = SpeechManager