import os
import sys
import json
import queue
import re
import threading
from typing import Tuple, Optional

# Attempt optional imports for Vosk & PyAudio
try:
    import pyaudio
    from vosk import Model, KaldiRecognizer
    AUDIO_DEPS_INSTALLED = True
except ImportError:
    AUDIO_DEPS_INSTALLED = False
    pyaudio = None
    Model = None
    KaldiRecognizer = None


def sanitize_person_name(raw_name: str) -> str:
    """
    Cleans person names to remove location phrases, polite words, and extraneous tokens.
    e.g. 'alex directly ahead of you' -> 'Alex'
    """
    if not raw_name:
        return "Alex"

    name = raw_name.lower().strip()

    # Remove location suffixes like "directly ahead of you", "on my left", "in front of me"
    location_patterns = [
        r"\s+(?:directly\s+ahead(?:\s+of\s+(?:you|me))?)",
        r"\s+(?:ahead(?:\s+of\s+(?:you|me))?)",
        r"\s+(?:in\s+front(?:\s+of\s+(?:you|me))?)",
        r"\s+(?:on\s+(?:your|my|the)?\s*(?:left|right))",
        r"\s+(?:at\s+(?:the)?\s*(?:center|left|right))",
        r"\s+(?:please|thank\s+you|thanks|now|here)$"
    ]
    for pattern in location_patterns:
        name = re.sub(pattern, "", name, flags=re.IGNORECASE)

    # Strip leading noise / filler words
    name = re.sub(r"^(?:or\s+that\s+|or\s+|that\s+|is\s+|a\s+|an\s+|the\s+|as\s+)", "", name.strip(), flags=re.IGNORECASE)
    name = name.strip()

    tokens = name.split()
    if len(tokens) > 2:
        loc_words = {"directly", "ahead", "front", "left", "right", "center", "on", "in", "at", "of", "you", "me"}
        filtered = []
        for t in tokens:
            if t in loc_words:
                break
            filtered.append(t)
        if filtered:
            name = " ".join(filtered[:2])
        else:
            name = tokens[0]

    # If all tokens were stripped or only noise left, default to Alex
    if not name or name in ["or that lives", "lives", "xyz", "person"]:
        return "Alex"

    return name.title()


class CommandIntent:
    # System Lifecycle
    SYSTEM_WAKE = "SYSTEM_WAKE"
    WAKE = "SYSTEM_WAKE"
    SYSTEM_SLEEP = "SYSTEM_SLEEP"
    SLEEP = "SYSTEM_SLEEP"

    # Operational Modes
    MODE_BACKGROUND_ASSIST = "MODE_BACKGROUND_ASSIST"
    MODE_NAVIGATION = "MODE_NAVIGATION"
    MODE_DESTINATION_NAV = "MODE_DESTINATION_NAV"
    MODE_FREEFORM_NAV = "MODE_FREEFORM_NAV"
    MODE_CLASSROOM = "MODE_CLASSROOM"
    MODE_TEXT_READER = "MODE_TEXT_READER"

    # Spatial Memory & Identification
    REMEMBER_NAMED = "REMEMBER_PERSON"       # Aliased for backward compatibility
    REMEMBER_PERSON = "REMEMBER_PERSON"
    REMEMBER_GENERIC = "REMEMBER"            # Aliased for backward compatibility
    REMEMBER = "REMEMBER"
    RECALL_ENTITY = "RECALL"                 # Aliased for backward compatibility
    RECALL = "RECALL"

    UNKNOWN = "UNKNOWN"


class VoiceCommandListener:
    """
    Background voice listener operating on a separate thread to prevent
    blocking camera acquisition and YOLO inference.
    """

    def __init__(self, model_path: str = "vosk-model", speech_manager=None):
        self.command_queue = queue.Queue()
        self.is_listening = False
        self._thread = None
        self.vosk_available = False
        self.vosk_model = None
        self.speech_manager = speech_manager

        if not AUDIO_DEPS_INSTALLED:
            print("[Listener Info] 'vosk' or 'pyaudio' is not yet installed in this environment.")
            print("                Voice recognition will run in simulated / manual trigger mode.")
            print("                (Press 'r' to remember object, 'f' to remember face/person, or inject commands)")
            return

        if os.path.exists(model_path):
            print(f"[Listener] Loading Vosk model from '{model_path}'...")
            try:
                old_stderr = sys.stderr
                sys.stderr = open(os.devnull, 'w')
                self.vosk_model = Model(model_path)
                sys.stderr = old_stderr
                self.vosk_available = True
                print("[Listener] Vosk model loaded successfully from path.")
            except Exception as e:
                print(f"[Listener Warning] Failed to initialize Vosk model: {e}")
                self.vosk_available = False
        else:
            # Fallback to cached default model by language
            try:
                print("[Listener] Loading cached Vosk offline speech model (lang='en-us')...")
                old_stderr = sys.stderr
                sys.stderr = open(os.devnull, 'w')
                self.vosk_model = Model(lang="en-us")
                sys.stderr = old_stderr
                self.vosk_available = True
                print("[Listener] Vosk speech recognition engine ready and listening on microphone.")
            except Exception as e:
                print(f"[Listener Warning] Could not load Vosk model: {e}")
                self.vosk_available = False

    def start_listening_background(self):
        """
        Starts background audio capture and speech recognition thread.
        """
        if not self.vosk_available or not AUDIO_DEPS_INSTALLED:
            return

        self.is_listening = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        print("[Listener] Background voice recognition thread started.")

    def _listen_loop(self):
        try:
            audio = pyaudio.PyAudio()
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                input=True,
                frames_per_buffer=8000
            )
            stream.start_stream()
            recognizer = KaldiRecognizer(self.vosk_model, 16000)

            while self.is_listening:
                data = stream.read(4000, exception_on_overflow=False)
                if len(data) == 0:
                    continue

                # Acoustic echo cancellation: ignore microphone audio while VAVIS speech output is active
                if self.speech_manager is not None and getattr(self.speech_manager, "is_speaking", False):
                    recognizer.Reset()
                    continue

                if recognizer.AcceptWaveform(data):
                    res = json.loads(recognizer.Result())
                    text = res.get("text", "").lower().strip()
                    if text:
                        self._process_spoken_text(text)

            stream.stop_stream()
            stream.close()
            audio.terminate()
        except Exception as e:
            print(f"[Listener Error] Audio stream error: {e}")

    def _process_spoken_text(self, text: str):
        intent, target = self._parse_intent(text)
        if intent != CommandIntent.UNKNOWN:
            print(f"[Listener Recognized] Intent: {intent} | Target: '{target}' | Raw: '{text}'")
            self.command_queue.put((intent, target, text))

    def _parse_intent(self, text: str) -> Tuple[str, Optional[str]]:
        """
        Parses user's spoken sentence into structured CommandIntent and target item/person.
        Supports the full 11-intent syntax matrix across system lifecycle, operational modes,
        and spatial memory.
        """
        text_clean = text.lower().strip()

        # 1. System Wake & Sleep
        if re.search(r"^(?:wake\s*up|hey\s+vavis|hello\s+vavis|vavis\s+wake\s*up|start|wake)$", text_clean):
            return CommandIntent.SYSTEM_WAKE, None

        if re.search(r"^(?:go\s+to\s+sleep|sleep|deactivate|stop\s+vavis|shut\s*down)$", text_clean):
            return CommandIntent.SYSTEM_SLEEP, None

        # 2. Operational Mode Switching
        # Destination Navigation: "navigate to room 302", "take me to library"
        m_dest = re.search(r"(?:navigate\s+to|take\s+me\s+to|directions\s+to|guide\s+me\s+to)\s+([a-z0-9\s]+)", text_clean)
        if m_dest:
            dest = m_dest.group(1).strip()
            dest = re.sub(r"\s+(please|now|here)$", "", dest)
            return CommandIntent.MODE_DESTINATION_NAV, dest

        # Freeform Hallway Navigation: "start freeform navigation", "hallway mode"
        if re.search(r"(?:start\s+)?(?:free\s*form|hallway|corridor)\s*(?:navigation|mode)?", text_clean):
            return CommandIntent.MODE_FREEFORM_NAV, None

        # General Navigation Mode: "activate navigation mode", "start navigation"
        if re.search(r"(?:activate\s+)?navigation\s*mode|start\s+navigation", text_clean):
            return CommandIntent.MODE_NAVIGATION, None

        # Background Assist Mode: "activate background assist", "background mode"
        if re.search(r"(?:activate\s+)?(?:background\s*(?:assist|mode)|assist\s*mode|passive\s*mode)", text_clean):
            return CommandIntent.MODE_BACKGROUND_ASSIST, None

        # Classroom Exploration: "classroom mode", "inspect scene", "explore room"
        if re.search(r"(?:classroom\s*mode|inspect\s*scene|explore\s*(?:room|classroom)|where\s+am\s+i)", text_clean):
            return CommandIntent.MODE_CLASSROOM, None

        # Text Reader: "read this", "read board", "text mode"
        if re.search(r"(?:read\s*(?:this|board|text|document)|text\s*reader|text\s*mode)", text_clean):
            return CommandIntent.MODE_TEXT_READER, None

        # 3. Spatial Memory & Entity Naming
        # Robust Person Recognition: handles "as", "is", direct names, or natural phrasing
        m_person = re.search(r"(?:remember|save|call|name)\s+(?:him|her|them|this\s+person|the\s+person|person|face|this\s+face|friend|guy|girl)\s*(?:as|is|called|named|to\s+be)?\s*([a-zA-Z\s]*)", text_clean)
        if not m_person:
            m_person = re.search(r"(?:this\s+is\s+my\s+friend\s+|this\s+is\s+)([a-zA-Z]+)", text_clean)

        if m_person:
            raw_target = m_person.group(1).strip() if m_person.groups() else ""
            name = sanitize_person_name(raw_target)
            return CommandIntent.REMEMBER_NAMED, name

        # Safety catch-all for any person-related remember request
        if re.search(r"\b(?:remember|save)\b.*\b(?:person|him|her|face|friend|guy)\b", text_clean):
            return CommandIntent.REMEMBER_NAMED, "Alex"

        # Remember general object: "remember [my/the] <item>" or "save [my/the] <item>"
        rem_match = re.search(r"(?:remember|save|note)\s+(?:my\s+|the\s+)?([a-z0-9\s]+)", text_clean)
        if rem_match:
            item = rem_match.group(1).strip()
            item = re.sub(r"\s+(please|now|here)$", "", item)
            # Ensure person phrases don't slip into object memory
            if any(w in item for w in ["person", "him", "her", "face"]):
                return CommandIntent.REMEMBER_NAMED, "Alex"
            return CommandIntent.REMEMBER_GENERIC, item

        # 4. Recall Entity / Object: "where is [my/the] <item>" or "find [my/the] <item>"
        rec_match = re.search(r"(?:where is|where's|find|locate|recall)\s+(?:my\s+|the\s+)?([a-z0-9\s]+)", text_clean)
        if rec_match:
            item = rec_match.group(1).strip()
            item = re.sub(r"\s+(please|now|here)$", "", item)
            return CommandIntent.RECALL_ENTITY, item

        return CommandIntent.UNKNOWN, None

    def poll_command(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Polls the non-blocking command queue.
        Returns: (intent, target, raw_text) or (None, None, None)
        """
        if not self.command_queue.empty():
            return self.command_queue.get()
        return None, None, None

    def inject_command(self, text: str):
        """
        Injects a text command into the processing pipeline (useful for manual testing & keyboard triggers).
        """
        self._process_spoken_text(text)

    def stop(self):
        """
        Stops the background listening thread.
        """
        self.is_listening = False

