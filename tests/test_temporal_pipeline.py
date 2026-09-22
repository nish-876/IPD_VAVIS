import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.temporal.state import TemporalStateStore, TrackedObjectState
from src.temporal.change_detection import ChangeDetector, EventType, SceneEvent
from src.decision.event_scoring import EventScorer
from src.decision.event_message import EventMessage
from src.communication.speech import SpeechManager


def test_hysteresis_and_temporal_confirmation():
    """
    Test that an object is only confirmed after N=3 consecutive detections,
    and handles single-frame flicker without firing false alarms.
    """
    store = TemporalStateStore()
    detector = ChangeDetector()

    # Frame 1: Transient detection
    store.update([{"track_id": 1, "class": "tv", "confidence": 0.8, "bbox": [50, 50, 200, 200]}], timestamp=1.0)
    assert len(store.get_confirmed_objects()) == 0
    events = detector.detect_changes(store, timestamp=1.0)
    assert len(events) == 0

    # Frame 2: Miss (flicker)
    store.update([], timestamp=1.1)
    assert len(store.get_confirmed_objects()) == 0
    events = detector.detect_changes(store, timestamp=1.1)
    assert len(events) == 0

    # Frame 3: Seen (consecutive = 1)
    store.update([{"track_id": 1, "class": "tv", "confidence": 0.8, "bbox": [50, 50, 200, 200]}], timestamp=1.2)
    assert len(store.get_confirmed_objects()) == 0

    # Frame 4: Seen (consecutive = 2)
    store.update([{"track_id": 1, "class": "tv", "confidence": 0.82, "bbox": [50, 50, 200, 200]}], timestamp=1.3)
    assert len(store.get_confirmed_objects()) == 0

    # Frame 5: Seen (consecutive = 3 -> CONFIRMED!)
    store.update([{"track_id": 1, "class": "tv", "confidence": 0.85, "bbox": [50, 50, 200, 200]}], timestamp=1.4)
    confirmed = store.get_confirmed_objects()
    assert len(confirmed) == 1
    assert confirmed[0].track_id == 1

    # Should trigger OBJECT_APPEARED event once
    events = detector.detect_changes(store, timestamp=1.4)
    assert len(events) == 1
    assert events[0].event_type == EventType.OBJECT_APPEARED
    assert events[0].track_id == 1

    # Frame 6: Seen again -> No new event (already announced)
    store.update([{"track_id": 1, "class": "tv", "confidence": 0.85, "bbox": [50, 50, 200, 200]}], timestamp=1.5)
    events = detector.detect_changes(store, timestamp=1.5)
    assert len(events) == 0


def test_occlusion_tolerance_and_disappearance():
    """
    Test that single-frame occlusion is tolerated, but M=5 consecutive misses triggers disappearance.
    """
    store = TemporalStateStore()
    detector = ChangeDetector()

    # Establish confirmed object
    for t in [1.0, 1.1, 1.2]:
        store.update([{"track_id": 2, "class": "chair", "confidence": 0.9, "bbox": [100, 100, 250, 250]}], timestamp=t)
        detector.detect_changes(store, timestamp=t)

    assert len(store.get_confirmed_objects()) == 1

    # 1 Miss frame (occlusion) -> object is still kept in confirmed state
    store.update([], timestamp=1.3)
    assert len(store.get_confirmed_objects()) == 1
    events = detector.detect_changes(store, timestamp=1.3)
    assert len(events) == 0

    # Resume seeing object -> consecutive_seen resets, consecutive_missing resets to 0
    store.update([{"track_id": 2, "class": "chair", "confidence": 0.9, "bbox": [100, 100, 250, 250]}], timestamp=1.4)
    assert len(store.get_confirmed_objects()) == 1

    # Now miss for 5 consecutive frames (M=5)
    for i in range(5):
        store.update([], timestamp=2.0 + (i * 0.1))
        events = detector.detect_changes(store, timestamp=2.0 + (i * 0.1))
        if i < 4:
            assert len(events) == 0

    # At 5th miss, disappearance event is produced
    assert len(events) == 1
    assert events[0].event_type == EventType.OBJECT_DISAPPEARED
    assert events[0].track_id == 2


def test_spatial_movement_and_approaching():
    """
    Test spatial position change and proximity (approach) detection.
    """
    store = TemporalStateStore()
    detector = ChangeDetector()
    msg_gen = EventMessage()

    # Frame 1-3: Confirmed on left (bbox x in 0..150)
    for t in [1.0, 1.1, 1.2]:
        store.update([{"track_id": 5, "class": "person", "confidence": 0.9, "bbox": [20, 50, 120, 250]}], timestamp=t)
        events = detector.detect_changes(store, timestamp=t)

    assert events[0].position == "left"
    msg = msg_gen.format_event(events[0])
    assert "person detected on your left" in msg

    # Move to center (bbox x in 250..350)
    store.update([{"track_id": 5, "class": "person", "confidence": 0.9, "bbox": [250, 50, 350, 250]}], timestamp=1.3)
    events = detector.detect_changes(store, timestamp=1.3)
    assert len(events) == 1
    assert events[0].event_type == EventType.OBJECT_MOVED
    assert events[0].position == "center"

    # Approaching (expand bounding box area by > 30%)
    # Original width=100, height=200 (area=20,000) -> new width=150, height=250 (area=37,500)
    store.update([{"track_id": 5, "class": "person", "confidence": 0.92, "bbox": [225, 30, 375, 280]}], timestamp=1.4)
    events = detector.detect_changes(store, timestamp=1.4)
    assert len(events) == 1
    assert events[0].event_type == EventType.OBJECT_APPROACHING
    assert events[0].priority >= 9


def test_speech_manager_priority_cooldown_and_cancellation():
    """
    Test SpeechManager priority queueing, cooldown suppression, and track cancellation.
    """
    # 1. Test Priority Queueing
    speech = SpeechManager(ttl=2.0, cooldown=5.0, enabled=True, autostart_worker=False)

    evt_low = SceneEvent(
        event_id="evt_low",
        event_type=EventType.OBJECT_APPEARED,
        track_id=10,
        class_name="chair",
        position="left",
        confidence=0.8,
        priority=3,
        timestamp=time.time(),
        expires_at=time.time() + 2.0
    )

    evt_high = SceneEvent(
        event_id="evt_high",
        event_type=EventType.OBJECT_APPROACHING,
        track_id=11,
        class_name="person",
        position="center",
        confidence=0.95,
        priority=10,
        timestamp=time.time(),
        expires_at=time.time() + 2.0
    )

    speech.submit_event(evt_low, "Chair on left")
    speech.submit_event(evt_high, "Caution person approaching")

    assert speech.get_queue_size() == 2

    # High priority item (-10) must be popped first
    first_item = speech.priority_queue.get()
    assert first_item[0] == -10
    assert first_item[4] == 11
    assert "person approaching" in first_item[3]

    # Second item is low priority (-3)
    second_item = speech.priority_queue.get()
    assert second_item[0] == -3
    assert second_item[4] == 10
    assert speech.get_queue_size() == 0

    # 2. Test Cooldown Mechanism
    # Record that chair appeared was announced just now
    speech.last_announced[("chair", EventType.OBJECT_APPEARED.lower())] = time.time()
    # Now trying to submit another normal chair appearance within cooldown should be rejected
    queued_status = speech.submit_event(evt_low, "Chair on left again")
    assert queued_status is False
    assert speech.stats["suppressed_cooldown_count"] == 1

    # 3. Test Cancellation
    evt_to_cancel = SceneEvent(
        event_id="evt_cancel",
        event_type=EventType.OBJECT_APPEARED,
        track_id=99,
        class_name="bottle",
        position="right",
        confidence=0.8,
        priority=3,
        timestamp=time.time(),
        expires_at=time.time() + 2.0
    )
    speech.submit_event(evt_to_cancel, "Bottle on right")
    assert speech.get_queue_size() == 1
    speech.cancel_events_for_track(99)

    cancelled_item = speech.priority_queue.get()
    assert cancelled_item[4] == 99  # track_id of evt_to_cancel
    validity_flag = cancelled_item[6]
    assert validity_flag[0] is False  # Flag has been invalidated


def test_speech_manager_ttl_expiration():
    """
    Test that stale/expired events are dropped before speech.
    """
    speech = SpeechManager(ttl=0.2, cooldown=5.0, enabled=True, autostart_worker=False)

    expired_event = SceneEvent(
        event_id="evt_expired",
        event_type=EventType.OBJECT_APPEARED,
        track_id=45,
        class_name="tv",
        position="center",
        confidence=0.8,
        priority=3,
        timestamp=time.time() - 5.0,
        expires_at=time.time() - 1.0  # Already expired
    )

    speech.submit_event(expired_event, "TV in front of you")
    assert speech.get_queue_size() == 1

    item = speech.priority_queue.get()
    expires_at = item[5]
    assert time.time() > expires_at  # Event is confirmed expired


if __name__ == "__main__":
    test_hysteresis_and_temporal_confirmation()
    test_occlusion_tolerance_and_disappearance()
    test_spatial_movement_and_approaching()
    test_speech_manager_priority_cooldown_and_cancellation()
    test_speech_manager_ttl_expiration()
    print("[PASS] All unit tests completed successfully!")
