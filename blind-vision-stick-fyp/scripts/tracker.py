"""
tracker.py — Object tracking, detection buffering, and obstacle memory.
"""

import math
import time
from collections import deque, Counter

from config import CFG


class Tracker:
    """Matches detections to existing tracks using centroid distance."""

    def __init__(self):
        self.objs    = {}
        self.next_id = 0

    def match(self, bbox, label):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        best, best_d = None, float('inf')

        for oid, o in self.objs.items():
            if o['label'] != label:
                continue
            d = math.hypot(cx - o['cx'], cy - o['cy'])
            if d < CFG["track_dist_px"] and d < best_d:
                best_d, best = d, oid

        if best is not None:
            o = self.objs[best]
            o.update(cx=cx, cy=cy, box=bbox,
                     seen=o['seen'] + 1, ts=time.time())
            return best

        oid = f"{label}_{self.next_id}"
        self.next_id += 1
        self.objs[oid] = dict(
            label=label, cx=cx, cy=cy,
            box=bbox, seen=1, ts=time.time())
        return oid

    def cleanup(self, timeout=2.0):
        now  = time.time()
        dead = [k for k, v in self.objs.items() if now - v['ts'] > timeout]
        for k in dead:
            self.objs.pop(k, None)


class DetBuffer:
    """Temporal smoothing buffer for detection zone and depth."""

    def __init__(self):
        self.buf = {}

    def add(self, oid, zone, depth_cat):
        self.buf.setdefault(oid, deque(maxlen=10)).append(
            {'zone': zone, 'depth': depth_cat, 't': time.time()})

    def confirmed(self, oid):
        if oid not in self.buf:
            return False
        recent = [d for d in self.buf[oid] if time.time() - d['t'] < 1.5]
        return len(recent) >= CFG["confirm_frames"]

    def stable(self, oid):
        if oid not in self.buf or not self.buf[oid]:
            return None, None
        dets   = list(self.buf[oid])[-6:]
        zones  = [d['zone']  for d in dets]
        depths = [d['depth'] for d in dets]
        return (Counter(zones).most_common(1)[0][0],
                Counter(depths).most_common(1)[0][0])

    def cleanup(self):
        now = time.time()
        for oid in list(self.buf):
            self.buf[oid] = deque(
                (d for d in self.buf[oid] if now - d['t'] < 5.0), maxlen=10)
            if not self.buf[oid]:
                del self.buf[oid]


class ObstacleMemory:
    """Short-term memory for obstacles across frames."""

    def __init__(self):
        self.mem = {}

    def update(self, obstacles):
        now = time.time()
        for o in obstacles:
            self.mem[o['id']] = {'obs': o, 'ts': now}

    def get_active(self):
        now      = time.time()
        self.mem = {k: v for k, v in self.mem.items()
                    if now - v['ts'] < CFG["obstacle_memory"]}
        return [v['obs'] for v in self.mem.values()]