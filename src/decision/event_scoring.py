from src.temporal.change_detection import SceneEvent
from config import (
    BASE_CLASS_RISK_WEIGHTS,
    SECTOR_WEIGHTS,
    HAZARD_SCORE_WALKING_THRESHOLD,
    HAZARD_SCORE_STATIONARY_THRESHOLD
)


class EventScorer:
    """
    Thread 4: Hazard Evaluation & 4-Factor Priority Scoring Engine.
    Evaluates active scene events using the formula:
    Priority Score = (Base Class Risk Weight) * (1 / Physical Distance Z) * (Closing Velocity Factor) * (Sector Weight)
    Applies motion-aware cognitive load policies (suppressing low-threat clutter while walking).
    """

    def __init__(self):
        self.base_weights = BASE_CLASS_RISK_WEIGHTS
        self.sector_weights = SECTOR_WEIGHTS

    def compute_threat_score(
        self,
        class_name: str,
        z_meters: float,
        velocity_z: float,
        position: str
    ) -> float:
        """
        4-Factor Threat Equation:
        Score = (Base Risk) * (1 / Z) * (1 + max(0, -v_z) * 1.5) * (Sector Weight)
        """
        # 1. Base Class Risk Weight
        base_risk = self.base_weights.get(class_name.lower(), self.base_weights.get("default", 1.0))

        # 2. Distance Factor (inverse square-like clamp to avoid infinity)
        distance_factor = 1.0 / max(0.40, z_meters)

        # 3. Closing Relative Velocity Factor
        # velocity_z is negative when approaching; positive when moving away
        closing_speed = max(0.0, -velocity_z)
        closing_factor = 1.0 + (closing_speed * 1.5)

        # 4. Sector Weight (center obstacles carry higher risk)
        sector_weight = self.sector_weights.get(position.lower(), 1.0)

        threat_score = base_risk * distance_factor * closing_factor * sector_weight
        return round(float(threat_score), 2)

    def score(self, event_or_changes, z_meters: float = 2.0, velocity_z: float = 0.0) -> float:
        """
        Calculates significance score.
        For SceneEvent: blends 4-factor threat score and event priority.
        """
        if isinstance(event_or_changes, SceneEvent):
            event = event_or_changes
            threat = self.compute_threat_score(
                class_name=event.class_name,
                z_meters=z_meters,
                velocity_z=velocity_z,
                position=event.position
            )
            # Combine threat score and base priority
            return round((threat * 0.6) + (event.priority * 0.4), 2)

        if isinstance(event_or_changes, dict):
            added = event_or_changes.get("added", [])
            removed = event_or_changes.get("removed", [])
            return float(len(added) + len(removed))

        return 1.0

    def is_significant(self, score_or_event, user_motion: dict = None, threshold=None) -> bool:
        """
        Applies motion-aware cognitive load policy:
        - When User Walking: Suppresses static low-hazard objects (furniture far away); dispatches urgent obstacles.
        - When User Stationary: Lowers filtering threshold to enable detailed environmental scanning.
        """
        is_walking = False
        if user_motion and isinstance(user_motion, dict):
            is_walking = user_motion.get("is_walking", False)

        # Determine adaptive threshold
        if threshold is not None:
            active_threshold = threshold
        elif is_walking:
            active_threshold = HAZARD_SCORE_WALKING_THRESHOLD
        else:
            active_threshold = HAZARD_SCORE_STATIONARY_THRESHOLD

        if isinstance(score_or_event, (int, float)):
            return score_or_event >= active_threshold

        if isinstance(score_or_event, SceneEvent):
            event = score_or_event

            # Critical events (priority >= 9, e.g. approaching hazard) always pass
            if event.priority >= 9:
                return True

            # If walking, suppress static clutter (disappeared, non-threatening items)
            if is_walking:
                if event.event_type.lower() in ["disappeared", "moved"]:
                    return False
                if event.class_name.lower() in ["bottle", "cup", "chair", "tv"] and event.priority < 7:
                    return False

            return event.priority >= 1 and event.confidence >= 0.35

        return True
