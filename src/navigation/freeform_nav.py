import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any


class FreeformNavigator:
    """
    Sub-Mode 2B: Free-Form Navigation Engine (Map-Free).
    Analyzes visual perspective lines, corridor geometry, and doorways
    to generate natural real-time waypoint descriptions:
    - Straight corridors
    - Corridor splits (T-junctions, L-turns, dead ends)
    - Open/closed doorways along left and right walls
    """

    def __init__(self):
        self.last_observation: Optional[str] = None
        self.observation_cooldown = 5.0  # seconds between repeated structural alerts
        self.last_announced_time = 0.0

    def analyze_frame_geometry(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Extracts structural hallway lines, vanishing point, and doorway candidates.
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Edge detection for perspective walls and floor boundaries
        edges = cv2.Canny(blurred, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=60, maxLineGap=20)

        left_lines = []
        right_lines = []
        horizontal_lines = []

        if lines is not None:
            for line in lines:
                coords = line.flatten() if hasattr(line, "flatten") else (line[0] if len(line) == 1 else line)
                if len(coords) < 4:
                    continue
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                dx = x2 - x1
                dy = y2 - y1
                if dx == 0:
                    continue
                slope = dy / float(dx)

                # Filter perspective corridor wall lines
                if slope < -0.3 and (x1 < w * 0.55 or x2 < w * 0.55):
                    left_lines.append((x1, y1, x2, y2))
                elif slope > 0.3 and (x1 > w * 0.45 or x2 > w * 0.45):
                    right_lines.append((x1, y1, x2, y2))
                elif abs(slope) < 0.15 and y1 > h * 0.4:
                    horizontal_lines.append((x1, y1, x2, y2))

        # 2. Estimate Hallway Structure
        corridor_type = "straight"
        confidence = 0.6

        # Strong horizontal line across central depth indicates T-junction or end of hallway
        if len(horizontal_lines) >= 3 and len(left_lines) >= 1 and len(right_lines) >= 1:
            corridor_type = "t_junction"
            confidence = 0.8
        elif len(left_lines) >= 2 and len(right_lines) == 0:
            corridor_type = "l_turn_right"
            confidence = 0.7
        elif len(right_lines) >= 2 and len(left_lines) == 0:
            corridor_type = "l_turn_left"
            confidence = 0.7
        elif len(left_lines) >= 1 and len(right_lines) >= 1:
            corridor_type = "straight"
            confidence = 0.85

        # 3. Detect Doorway Candidates (vertical rectangular frames)
        doorways = self._detect_doorways(edges, w, h)

        return {
            "corridor_type": corridor_type,
            "confidence": confidence,
            "doorways": doorways,
            "line_count": len(lines) if lines is not None else 0
        }

    def _detect_doorways(self, edges: np.ndarray, w: int, h: int) -> List[Dict[str, Any]]:
        """
        Detects vertical rectangular contours matching doorway proportions.
        """
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        doorways = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 3000:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / float(max(1, bw))

            # Doorways have vertical aspect ratio (height ~ 1.8 to 3.0 times width)
            if 1.6 <= aspect <= 3.2 and bh > h * 0.35:
                side = "left" if (x + bw / 2.0) < w / 3.0 else ("right" if (x + bw / 2.0) > 2.0 * w / 3.0 else "center")
                doorways.append({
                    "bbox": [x, y, x + bw, y + bh],
                    "side": side,
                    "is_open": True  # Default open heuristic
                })

        return doorways[:2]

    def generate_observation(self, analysis: Dict[str, Any]) -> Optional[str]:
        """
        Converts geometric hallway analysis into clear, natural accessibility advice.
        """
        ctype = analysis.get("corridor_type", "straight")
        doorways = analysis.get("doorways", [])

        # Priority A: Junctions & Corridor Splits
        if ctype == "t_junction":
            return "Corridor splits left and right directly ahead."
        elif ctype == "l_turn_left":
            return "Corridor turns left ahead."
        elif ctype == "l_turn_right":
            return "Corridor turns right ahead."

        # Priority B: Doorways along walls
        if doorways:
            d = doorways[0]
            side = d["side"]
            pos_phrase = f"on your {side}" if side in ["left", "right"] else "directly ahead"
            state_str = "Open doorway" if d["is_open"] else "Doorway"
            return f"{state_str} {pos_phrase}."

        return None

