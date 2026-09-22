from src.temporal.change_detection import EventType, SceneEvent


class EventMessage:
    """
    Converts detected semantic scene events into clear, natural, assistive-friendly speech text.
    """

    def format_event(self, event: SceneEvent) -> str:
        """
        Formats a single SceneEvent into a concise spoken alert.
        """
        cls = event.class_name.lower()
        pos = event.position.lower()
        evt_type = event.event_type

        if evt_type == EventType.OBJECT_APPEARED:
            if pos == "center":
                return f"{cls} detected in front of you."
            else:
                return f"{cls} detected on your {pos}."

        elif evt_type == EventType.OBJECT_DISAPPEARED:
            return f"{cls} on {pos} is no longer in view."

        elif evt_type == EventType.OBJECT_MOVED:
            return f"{cls} moved to your {pos}."

        elif evt_type == EventType.OBJECT_APPROACHING:
            if pos == "center":
                return f"Caution, {cls} approaching directly ahead."
            else:
                return f"{cls} approaching on your {pos}."

        elif evt_type == EventType.OBJECT_MOVING_AWAY:
            return f"{cls} moving away on your {pos}."

        return f"{cls} on {pos}."

    def generate(self, changes_or_event):
        """
        Handles both single SceneEvent and legacy changes dictionary.
        """
        if isinstance(changes_or_event, SceneEvent):
            return self.format_event(changes_or_event)

        if isinstance(changes_or_event, list):
            return " ".join([self.format_event(e) if isinstance(e, SceneEvent) else str(e) for e in changes_or_event])

        if isinstance(changes_or_event, dict):
            messages = []
            for object_type, position in changes_or_event.get("added", []):
                messages.append(f"{object_type} detected on your {position}.")
            for object_type, position in changes_or_event.get("removed", []):
                messages.append(f"{object_type} is no longer detected on your {position}.")
            return " ".join(messages)

        return str(changes_or_event)