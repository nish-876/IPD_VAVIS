class ChangeDetector:
    """
    Detects semantic changes between consecutive scene states.
    """

    def compare(self, previous_state, current_state):
        previous_objects = previous_state.get_objects()
        current_objects = current_state.get_objects()

        previous_set = {
            (obj["type"], obj["position"])
            for obj in previous_objects
        }

        current_set = {
            (obj["type"], obj["position"])
            for obj in current_objects
        }

        added = current_set - previous_set
        removed = previous_set - current_set

        return {
            "added": list(added),
            "removed": list(removed)
        }