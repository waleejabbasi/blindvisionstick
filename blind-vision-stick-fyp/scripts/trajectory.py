"""
trajectory.py — Object trajectory tracking and approach prediction.
"""

import time
import math
import numpy as np
from collections import deque

from config import CFG


class TrajectoryTracker:
    """Tracks object positions over time and predicts future location."""

    def __init__(self):
        self.positions = {}

    def update(self, oid, cx, cy, depth_m):
        if oid not in self.positions:
            self.positions[oid] = deque(maxlen=CFG["trajectory_frames"])
        self.positions[oid].append(
            (time.time(), cx, cy, depth_m if depth_m else 99.0))

    def predict(self, oid, predict_sec=None):
        if predict_sec is None:
            predict_sec = CFG["predict_seconds"]
        pts = self.positions.get(oid)
        if not pts or len(pts) < 4:
            return None, None, None, False

        pts_list = list(pts)
        times    = np.array([p[0] for p in pts_list])
        cxs      = np.array([p[1] for p in pts_list])
        depths   = np.array([p[3] for p in pts_list])

        t0       = times[0]
        tn       = times - t0
        t_future = tn[-1] + predict_sec

        try:
            cx_fit  = np.polyfit(tn, cxs,   1)
            dep_fit = np.polyfit(tn, depths, 1)

            pred_cx  = float(np.polyval(cx_fit,  t_future))
            pred_dep = float(np.polyval(dep_fit, t_future))

            is_approaching = dep_fit[0] < -0.15
            return pred_cx, None, pred_dep, is_approaching
        except Exception:
            return None, None, None, False

    def get_velocity(self, oid):
        pts = self.positions.get(oid)
        if not pts or len(pts) < 2:
            return 0.0, 0.0, 0.0
        p1, p2 = list(pts)[-2], list(pts)[-1]
        dt = p2[0] - p1[0]
        if dt < 0.01:
            return 0.0, 0.0, 0.0
        return (p2[1] - p1[1]) / dt, (p2[2] - p1[2]) / dt, (p2[3] - p1[3]) / dt

    def cleanup(self, keep):
        for k in list(self.positions):
            if k not in keep:
                del self.positions[k]