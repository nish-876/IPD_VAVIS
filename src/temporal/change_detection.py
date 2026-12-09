import time
import uuid
from dataclasses import dataclass
from typing import Optional
from config import EVENT_TTL_SECONDS, EVENT_PRIORITIES


class EventType:
    OBJECT_APPEARED = "appeared"
    OBJECT_DISAPPEARED = "disappeared"
    OBJECT_MOVED = "moved"
    OBJECT_APPROACHING = "approaching"
    OBJECT_MOVING_AWAY = "moving_away"


@dataclass
class SceneEvent:
    """
    Structured representation of a semantic scene event.
    """
    event_id: str
    event_type: str
    track_id: int
    class_name: str
    position: str
    confidence: float
    priority: int
    timestamp: float
    expires_at: float
    message: str = ""
    is_valid: bool = True
    person_name: Optional[str] = None

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class ChangeDetector:
    """
    Detects semantic changes from the TemporalStateStore across frames.
    Generates discrete SceneEvent objects.
    """

    def __init__(self, ttl=EVENT_TTL_SECONDS):
        self.ttl = ttl
        self.event_counter = 0

    def compute_priority(self, class_name: str, event_type: str, position: str) -> int:
        """
        Determines event priority based on object class, event type, and position.
        """
        # Specific compound keys
        compound_key = f"{class_name.lower()}_{event_type.lower()}"
        if compound_key in EVENT_PRIORITIES:
            base_priority = EVENT_PRIORITIES[compound_key]
        elif f"object_{event_type.lower()}" in EVENT_PRIORITIES:
            base_priority = EVENT_PRIORITIES[f"object_{event_type.lower()}"]
        else:
            base_priority = EVENT_PRIORITIES.get("default", 1)

        # Center position boost for approaching objects or persons
        if position == "center" and event_type in (EventType.OBJECT_APPROACHING, EventType.OBJECT_APPEARED):
            base_priority = min(10, base_priority + 1)

        return base_priority

    def detect_changes(self, state_store, timestamp=None):
        """
        Evaluates the TemporalStateStore and produces a list of confirmed SceneEvent instances.
        """
        now = timestamp if timestamp is not None else time.time()
        events = []

        # 1. Check all active confirmed objects
        for obj in state_store.get_confirmed_objects():
            p_name = getattr(obj, "person_name", None)

            # Case A: Object newly confirmed and not yet announced
            if not obj.is_announced:
                obj.is_announced = True
                obj.last_announced_position = obj.position
                obj.last_announced_event = EventType.OBJECT_APPEARED
                obj.last_announced_time = now

                self.event_counter += 1
                priority = self.compute_priority(obj.class_name, EventType.OBJECT_APPEARED, obj.position)

                events.append(SceneEvent(
                    event_id=f"evt_{self.event_counter}_{uuid.uuid4().hex[:6]}",
                    event_type=EventType.OBJECT_APPEARED,
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    position=obj.position,
                    confidence=obj.smoothed_confidence,
                    priority=priority,
                    timestamp=now,
                    expires_at=now + self.ttl,
                    person_name=p_name
                ))
                continue

            # Case B: Spatial position changed (e.g. left -> center)
            if obj.position != obj.last_announced_position:
                old_pos = obj.last_announced_position
                obj.last_announced_position = obj.position
                obj.last_announced_event = EventType.OBJECT_MOVED
                obj.last_announced_time = now

                self.event_counter += 1
                priority = self.compute_priority(obj.class_name, EventType.OBJECT_MOVED, obj.position)

                events.append(SceneEvent(
                    event_id=f"evt_{self.event_counter}_{uuid.uuid4().hex[:6]}",
                    event_type=EventType.OBJECT_MOVED,
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    position=obj.position,
                    confidence=obj.smoothed_confidence,
                    priority=priority,
                    timestamp=now,
                    expires_at=now + self.ttl,
                    person_name=p_name
                ))

            # Case C: Proximity / Motion change (Approaching or Moving away)
            proximity = obj.check_proximity_change()
            last_event_time = getattr(obj, "last_announced_time", 0.0)
            last_event = getattr(obj, "last_announced_event", None)

            if proximity == "approaching":
                # Suppress spamming if already announced approaching in the last 4 seconds
                if last_event == EventType.OBJECT_APPROACHING and (now - last_event_time) < 4.0:
                    continue

                obj.last_announced_event = EventType.OBJECT_APPROACHING
                obj.last_announced_time = now

                self.event_counter += 1
                priority = self.compute_priority(obj.class_name, EventType.OBJECT_APPROACHING, obj.position)

                events.append(SceneEvent(
                    event_id=f"evt_{self.event_counter}_{uuid.uuid4().hex[:6]}",
                    event_type=EventType.OBJECT_APPROACHING,
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    position=obj.position,
                    confidence=obj.smoothed_confidence,
                    priority=priority,
                    timestamp=now,
                    expires_at=now + self.ttl,
                    person_name=p_name
                ))
            elif proximity == "moving_away":
                # Suppress spamming if already announced moving away in the last 6 seconds
                if last_event == EventType.OBJECT_MOVING_AWAY and (now - last_event_time) < 6.0:
                    continue

                obj.last_announced_event = EventType.OBJECT_MOVING_AWAY
                obj.last_announced_time = now

                self.event_counter += 1
                priority = self.compute_priority(obj.class_name, EventType.OBJECT_MOVING_AWAY, obj.position)

                events.append(SceneEvent(
                    event_id=f"evt_{self.event_counter}_{uuid.uuid4().hex[:6]}",
                    event_type=EventType.OBJECT_MOVING_AWAY,
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    position=obj.position,
                    confidence=obj.smoothed_confidence,
                    priority=priority,
                    timestamp=now,
                    expires_at=now + self.ttl,
                    person_name=p_name
                ))

        # 2. Check pruned (lost) objects
        lost_objects = state_store.prune_lost_objects()
        for lost_obj in lost_objects:
            # Only announce disappearance if it was previously confirmed and announced
            if lost_obj.is_announced:
                self.event_counter += 1
                priority = self.compute_priority(lost_obj.class_name, EventType.OBJECT_DISAPPEARED, lost_obj.position)
                lost_p_name = getattr(lost_obj, "person_name", None)

                events.append(SceneEvent(
                    event_id=f"evt_{self.event_counter}_{uuid.uuid4().hex[:6]}",
                    event_type=EventType.OBJECT_DISAPPEARED,
                    track_id=lost_obj.track_id,
                    class_name=lost_obj.class_name,
                    position=lost_obj.position,
                    confidence=lost_obj.smoothed_confidence,
                    priority=priority,
                    timestamp=now,
                    expires_at=now + self.ttl,
                    person_name=lost_p_name
                ))

        return events

    # Backward compatibility method
    def compare(self, previous_state, current_state):
        """
        Legacy compare method for raw object sets.
        """
        previous_objects = previous_state.get_objects() if hasattr(previous_state, "get_objects") else []
        current_objects = current_state.get_objects() if hasattr(current_state, "get_objects") else []

        previous_set = {(obj.get("type", obj.get("class")), obj.get("position")) for obj in previous_objects}
        current_set = {(obj.get("type", obj.get("class")), obj.get("position")) for obj in current_objects}

        return {
            "added": list(current_set - previous_set),
            "removed": list(previous_set - current_set)
        }