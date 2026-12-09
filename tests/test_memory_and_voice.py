import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.temporal.state import TrackedObjectState, TemporalStateStore
from src.temporal.change_detection import ChangeDetector, EventType, SceneEvent
from src.decision.event_message import EventMessage
from src.memory.memory_manager import VisualMemoryManager, MemoryItem, PersonMemoryItem
from src.communication.listener import VoiceCommandListener, CommandIntent


def test_object_visual_memory():
    """
    Test storing and recalling general objects in VisualMemoryManager.
    """
    memory = VisualMemoryManager(storage_dir="logs/test_memory")

    # Mock objects in view
    obj_bottle = TrackedObjectState(track_id=1, class_name="bottle", confidence=0.88, bbox=[250, 100, 350, 300])
    obj_bottle.is_confirmed = True
    obj_chair = TrackedObjectState(track_id=2, class_name="chair", confidence=0.85, bbox=[50, 100, 150, 300])
    obj_chair.is_confirmed = True

    confirmed = [obj_bottle, obj_chair]
    mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Remember bottle
    msg = memory.remember_object("bottle", confirmed, current_frame=mock_frame)
    assert "Remembered your bottle directly ahead of you" in msg
    assert "bottle" in memory.memory_store

    # 2. Recall while still in live view
    recall_live = memory.recall_object("bottle", confirmed)
    assert "Your bottle is currently in view, directly ahead of you." in recall_live

    # 3. Recall when out of live view (using stored memory)
    recall_stored = memory.recall_object("bottle", confirmed_objects=[obj_chair])
    assert "Your bottle was last seen directly ahead" in recall_stored
    assert "recorded just a moment ago" in recall_stored

    # 4. Unknown item recall
    recall_unknown = memory.recall_object("keys", confirmed_objects=[obj_chair])
    assert "I have no memory of where your keys is." in recall_unknown
    print("[PASS] test_object_visual_memory passed")


def test_person_face_memory_and_recognition():
    """
    Test remembering a person by face/appearance as 'XYZ' and recognizing them.
    """
    memory = VisualMemoryManager(storage_dir="logs/test_memory")

    # Mock person in view
    person_obj = TrackedObjectState(track_id=10, class_name="person", confidence=0.92, bbox=[200, 50, 400, 450])
    person_obj.is_confirmed = True
    confirmed = [person_obj]

    # Create mock frame with distinct pattern in head region
    mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_frame[50:180, 220:380] = [170, 150, 130]  # simulated face skin/tones

    # 1. Remember him as Alex
    resp = memory.remember_person("Alex", confirmed, current_frame=mock_frame)
    assert "Remembered this person as Alex" in resp
    assert person_obj.person_name == "Alex"
    assert "alex" in memory.known_people

    # 2. Extract query crop (similar face) and test matching
    query_crop = mock_frame[50:180, 220:380]
    matched = memory.match_person(query_crop)
    assert matched is not None
    matched_name, score = matched
    assert matched_name.lower() == "alex"
    assert score >= 0.70

    # 3. Recall person live in view
    recall_live = memory.recall_object("Alex", confirmed)
    assert "Alex is currently in view, directly ahead of you." in recall_live

    # 4. Recall person when out of view
    recall_stored = memory.recall_object("Alex", confirmed_objects=[])
    assert "Alex was last seen directly ahead" in recall_stored
    print("[PASS] test_person_face_memory_and_recognition passed")


def test_voice_command_parsing():
    """
    Test parsing natural voice commands for remember person, remember object, and recall.
    """
    listener = VoiceCommandListener(model_path="non_existent_path")

    # Remember person variants
    intent, target = listener._parse_intent("remember him as John")
    assert intent == CommandIntent.REMEMBER_PERSON and target.lower() == "john"

    intent, target = listener._parse_intent("remember her as Sarah")
    assert intent == CommandIntent.REMEMBER_PERSON and target.lower() == "sarah"

    intent, target = listener._parse_intent("remember this person as Alex")
    assert intent == CommandIntent.REMEMBER_PERSON and target.lower() == "alex"

    intent, target = listener._parse_intent("remember him as alex directly ahead of you")
    assert intent == CommandIntent.REMEMBER_PERSON and target == "Alex"

    intent, target = listener._parse_intent("call him Michael")
    assert intent == CommandIntent.REMEMBER_PERSON and target.lower() == "michael"

    # Remember object variants
    intent, target = listener._parse_intent("remember my keys")
    assert intent == CommandIntent.REMEMBER and target == "keys"

    intent, target = listener._parse_intent("save the bottle")
    assert intent == CommandIntent.REMEMBER and target == "bottle"

    intent, target = listener._parse_intent("note my backpack")
    assert intent == CommandIntent.REMEMBER and target == "backpack"

    # Recall variants
    intent, target = listener._parse_intent("where is my bottle")
    assert intent == CommandIntent.RECALL and target == "bottle"

    intent, target = listener._parse_intent("find my keys")
    assert intent == CommandIntent.RECALL and target == "keys"

    intent, target = listener._parse_intent("where's Alex")
    assert intent == CommandIntent.RECALL and target == "alex"

    # Queue injection and polling
    listener.inject_command("remember him as David")
    p_intent, p_target, p_raw = listener.poll_command()
    assert p_intent == CommandIntent.REMEMBER_PERSON and p_target.lower() == "david"
    print("[PASS] test_voice_command_parsing passed")


def test_event_message_formatting_with_person_name():
    """
    Test that accessibility messages use the person's name ('XYZ') instead of 'A person'.
    """
    msg_gen = EventMessage()

    # Anonymous person events
    evt_anon_app = SceneEvent("1", EventType.OBJECT_APPEARED, 1, "person", "center", 0.9, 7, 0, 0)
    assert msg_gen.format_event(evt_anon_app) == "A person detected directly ahead of you."

    evt_anon_appr = SceneEvent("2", EventType.OBJECT_APPROACHING, 1, "person", "center", 0.9, 10, 0, 0)
    assert msg_gen.format_event(evt_anon_appr) == "Caution, a person is approaching directly ahead."

    evt_anon_dis = SceneEvent("3", EventType.OBJECT_DISAPPEARED, 1, "person", "left", 0.9, 2, 0, 0)
    assert msg_gen.format_event(evt_anon_dis) == "The person on your left is no longer in view."

    # Named person events (XYZ)
    evt_named_app = SceneEvent("4", EventType.OBJECT_APPEARED, 1, "person", "center", 0.9, 7, 0, 0, person_name="XYZ")
    assert msg_gen.format_event(evt_named_app) == "Xyz detected directly ahead of you."

    evt_named_appr = SceneEvent("5", EventType.OBJECT_APPROACHING, 1, "person", "center", 0.9, 10, 0, 0, person_name="XYZ")
    assert msg_gen.format_event(evt_named_appr) == "Caution, Xyz is approaching directly ahead."

    evt_named_dis = SceneEvent("6", EventType.OBJECT_DISAPPEARED, 1, "person", "right", 0.9, 2, 0, 0, person_name="XYZ")
    assert msg_gen.format_event(evt_named_dis) == "Xyz on your right is no longer in view."

    evt_named_mov = SceneEvent("7", EventType.OBJECT_MOVED, 1, "person", "left", 0.9, 6, 0, 0, person_name="XYZ")
    assert msg_gen.format_event(evt_named_mov) == "Xyz has moved on your left."

    # General object events
    evt_bottle = SceneEvent("8", EventType.OBJECT_APPEARED, 2, "bottle", "center", 0.85, 3, 0, 0)
    assert msg_gen.format_event(evt_bottle) == "A bottle detected directly ahead of you."

    print("[PASS] test_event_message_formatting_with_person_name passed")


if __name__ == "__main__":
    test_object_visual_memory()
    test_person_face_memory_and_recognition()
    test_voice_command_parsing()
    test_event_message_formatting_with_person_name()
    print("\n[SUCCESS] All memory, voice, and face recognition unit tests passed!")

