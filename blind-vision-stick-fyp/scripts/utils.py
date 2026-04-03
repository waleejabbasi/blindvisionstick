"""
utils.py — Helper classes: EscalationTracker and ModeDetector.
"""

import time
from collections import deque

from config import CFG, OBJECTS, DEPTH_ORDER


class EscalationTracker:
    """
    Escalates or de-escalates alert level based on object approach trend.
    If object is getting closer over time → level goes up.
    If moving away → level goes down.
    """

    LEVELS = ["info", "warning", "urgent"]

    def __init__(self):
        self.history = {}

    def get_level(self, oid, depth_cat, base_level):
        now = time.time()
        if oid not in self.history:
            self.history[oid] = deque(maxlen=12)

        self.history[oid].append((now, depth_cat))
        recent = [h for h in self.history[oid]
                  if now - h[0] < CFG["escalation_window"]]

        if len(recent) < 3:
            return base_level

        depths   = [DEPTH_ORDER.get(h[1], 3) for h in recent]
        trend    = depths[-1] - depths[0]
        base_idx = self.LEVELS.index(base_level) if base_level in self.LEVELS else 0

        if trend < -0.5:
            new_idx = min(base_idx + 1, len(self.LEVELS) - 1)
        elif trend > 0.5:
            new_idx = max(base_idx - 1, 0)
        else:
            new_idx = base_idx

        return self.LEVELS[new_idx]

    def cleanup(self, keep):
        for k in list(self.history):
            if k not in keep:
                del self.history[k]


class ModeDetector:
    """
    Auto-detects indoor/outdoor mode based on which object classes are seen.
    Can also be forced to a specific mode.
    """

    def __init__(self):
        self.mode    = CFG["mode"]
        self.history = deque(maxlen=50)

    def update(self, obstacles):
        if self.mode != "auto":
            return self.mode

        indoor_score = outdoor_score = 0
        for o in obstacles:
            info = OBJECTS.get(o['type'])
            if info:
                env = info[4]
                if env == "indoor":
                    indoor_score += 1
                elif env == "outdoor":
                    outdoor_score += 1

        if indoor_score > outdoor_score:
            self.history.append("indoor")
        elif outdoor_score > indoor_score:
            self.history.append("outdoor")

        if not self.history:
            return "outdoor"

        ic = self.history.count("indoor")
        oc = self.history.count("outdoor")
        return "indoor" if ic > oc else "outdoor"

    def force(self, mode):
        self.mode = mode
        print(f"  Mode forced: {mode.upper()}")