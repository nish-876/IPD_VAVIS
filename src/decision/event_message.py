import re
from src.temporal.change_detection import EventType, SceneEvent


class EventMessage:
    """
    Converts detected semantic scene events into clear, natural, accessibility-focused spoken text.
    Supports named individuals (e.g. "XYZ detected directly ahead of you") and general objects.
    """

    def format_event(self, event: SceneEvent) -> str:
        """
        Formats a single SceneEvent into a natural, spoken assistive guidance alert.
        """
        cls = event.class_name.lower().strip()
        pos = event.position.lower().strip()
        evt_type = event.event_type

        # Natural accessibility location phrasing
        if pos == "center":
            loc_general = "directly ahead of you"
            loc_motion = "directly ahead"
        elif pos in ["left", "right"]:
            loc_general = f"on your {pos}"
            loc_motion = f"on your {pos}"
        else:
            loc_general = f"at {pos}" if pos else "in view"
            loc_motion = f"at {pos}" if pos else "in view"

        # Check for recognized person identity
        person_name = getattr(event, "person_name", None)
        if person_name:
            # Strip any accidental location suffixes from the person's name
            clean_name = re.sub(
                r"\s+(?:directly\s+ahead(?:\s+of\s+(?:you|me))?|ahead(?:\s+of\s+(?:you|me))?|in\s+front(?:\s+of\s+(?:you|me))?|on\s+(?:your|my|the)?\s*(?:left|right)).*$",
                "",
                person_name,
                flags=re.IGNORECASE
            ).strip()
            subject = clean_name.title() if clean_name else "XYZ"
        else:
            article = "an" if cls[0] in "aeiou" else "a"
            subject = f"{article.capitalize()} {cls}"

        evt_str = str(evt_type.value if hasattr(evt_type, "value") else evt_type).lower()

        # Check 'disappeared' before 'appeared' because 'appeared' is a substring of 'disappeared'
        if "disappeared" in evt_str:
            if person_name:
                return f"{subject} {loc_motion} is no longer in view."
            return f"The {cls} {loc_motion} is no longer in view."

        elif "appeared" in evt_str:
            return f"{subject} detected {loc_general}."

        elif "approaching" in evt_str:
            if person_name:
                return f"Caution, {subject} is approaching {loc_motion}."
            return f"Caution, {article} {cls} is approaching {loc_motion}."

        elif "moving_away" in evt_str or "away" in evt_str:
            if person_name:
                return f"{subject} is moving away {loc_motion}."
            return f"The {cls} is moving away {loc_motion}."

        elif "moved" in evt_str:
            if person_name:
                return f"{subject} has moved {loc_motion}."
            return f"The {cls} has moved {loc_motion}."

        return f"{subject} is {loc_general}."

    def generate(self, changes_or_event):
        """
        Handles single SceneEvent, list of events, and legacy changes dictionary.
        """
        if isinstance(changes_or_event, SceneEvent):
            return self.format_event(changes_or_event)

        if isinstance(changes_or_event, list):
            return " ".join([self.format_event(e) if isinstance(e, SceneEvent) else str(e) for e in changes_or_event])

        if isinstance(changes_or_event, dict):
            messages = []
            for object_type, position in changes_or_event.get("added", []):
                pos_str = "directly ahead" if position == "center" else f"on your {position}"
                article = "an" if object_type[0].lower() in "aeiou" else "a"
                messages.append(f"{article.capitalize()} {object_type} detected {pos_str}.")
            for object_type, position in changes_or_event.get("removed", []):
                pos_str = "directly ahead" if position == "center" else f"on your {position}"
                messages.append(f"The {object_type} {pos_str} is no longer in view.")
            return " ".join(messages)

        return str(changes_or_event)
