from src.temporal.change_detection import SceneEvent


class EventScorer:
    """
    Assigns a score to semantic changes/events and
    determines whether the change should trigger an announcement.
    """

    def score(self, event_or_changes):
        """
        Computes a significance score.
        For SceneEvent: combines priority and confidence.
        For legacy dict: sum of added and removed items.
        """
        if isinstance(event_or_changes, SceneEvent):
            # Weighted score between priority (1-10) and confidence (0-1)
            return (event_or_changes.priority * 0.7) + (event_or_changes.confidence * 3.0)

        if isinstance(event_or_changes, dict):
            added = event_or_changes.get("added", [])
            removed = event_or_changes.get("removed", [])
            return len(added) + len(removed)

        return 1.0

    def is_significant(self, score_or_event, threshold=1.0):
        if isinstance(score_or_event, (int, float)):
            return score_or_event >= threshold
        if isinstance(score_or_event, SceneEvent):
            return score_or_event.priority >= 1 and score_or_event.confidence >= 0.35
        return True