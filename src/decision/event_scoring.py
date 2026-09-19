from config import CHANGE_THRESHOLD


class EventScorer:
    """
    Assigns a score to semantic changes and
    determines whether the change should trigger an event.
    """

    def score(self, changes):
        added = changes["added"]
        removed = changes["removed"]

        return len(added) + len(removed)

    def is_significant(self, score):
        return score >= CHANGE_THRESHOLD