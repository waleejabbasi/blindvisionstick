"""
detectors.py — Wall, door, unknown-obstacle detectors.
"""

import time, math, cv2
import numpy as np
from collections import deque
from config import CFG


# ═══════════════════════════════════════════════════════════
#  WALL DETECTOR  (working — no changes)
# ═══════════════════════════════════════════════════════════
class WallDetector:
    def __init__(self):
        self.history = deque(maxlen=CFG.get("wall_history_len", 12))
        self.confirmed = False
        self.last_false_t = 0.0
        self.door_detected_this_frame = False

    def _strip_is_wall(self, bgr):
        if bgr.size == 0: return False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if h < 20 or w < 10: return False
        if float(np.var(gray)) > CFG.get("wall_variance_max", 150): return False
        if float(np.var(cv2.Laplacian(gray, cv2.CV_64F))) > CFG.get("wall_laplacian_max", 40): return False
        tv = float(np.var(gray[:h//2])); bv = float(np.var(gray[h//2:]))
        if bv > tv * 1.8 and bv > 55: return False
        if w >= 9:
            t = w // 3
            cols = [float(np.mean(gray[:,:t])), float(np.mean(gray[:,t:2*t])), float(np.mean(gray[:,2*t:]))]
            if max(cols) - min(cols) > 28: return False
        if float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)))) > 13.0: return False
        rm = np.mean(gray, axis=1)
        if len(rm) >= 4 and abs(np.polyfit(np.arange(len(rm)), rm, 1)[0]) > 0.28: return False
        edges = cv2.Canny(gray, 50, 130)
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h//3)))
        ve = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vk)
        cs = np.sum(ve > 0, axis=0)
        strong = np.where(cs > h * 0.20)[0]
        if len(strong) >= 2 and (strong[-1] - strong[0]) > w * 0.3: return False
        return True

    def detect(self, frame, pl, pr):
        if self.door_detected_this_frame:
            self.history.append(False)
            self.door_detected_this_frame = False
            return False, None
        H, W = frame.shape[:2]; pw = pr - pl
        if pw < 30: self.history.append(False); return False, None
        sw = max(20, pw // 5); cx = (pl + pr) // 2
        strips = [frame[H//6:H*5//6, pl+10:pl+10+sw], frame[H//6:H*5//6, cx-sw//2:cx+sw//2], frame[H//6:H*5//6, pr-10-sw:pr-10]]
        votes = sum(self._strip_is_wall(s) for s in strips if s.size > 0)
        is_wall = votes >= 2; self.history.append(is_wall)
        now = time.time()
        if not is_wall: self.last_false_t = now
        needed = CFG.get("wall_confirm_frames", 8); total = sum(self.history)
        stable = (now - self.last_false_t) > 1.5
        if total >= needed and stable: self.confirmed = True; return True, "very_close"
        if self.confirmed and total >= needed - 3 and stable: return True, "close"
        self.confirmed = False; return False, None


# ═══════════════════════════════════════════════════════════
#  DOOR DETECTOR — 3-of-4 evidence (FIXED from 2-of-4)
#
#  BUG: 2-of-4 was too loose — bookshelf + slight contrast = door
#  FIX: Now requires 3-of-4 evidence points.
#       Tightened: area 0.12-0.50 (was 0.10-0.65)
#                  min width 70px (was 50px)
#                  contrast threshold 12 (was 7)
#                  jamb density 0.06 (was 0.04)
# ═══════════════════════════════════════════════════════════
class DoorDetector:
    def __init__(self):
        # Longer history, lower confirm threshold for real doors
        self.history = deque(maxlen=10)

    def detect(self, frame, pl, pr, yolo_doors=None):
        if yolo_doors:
            self.history.append(True)
            if sum(self.history) >= 2: return yolo_doors[:1]
            return []

        H, W = frame.shape[:2]
        roi = frame[:, pl:pr]
        if roi.size == 0: self.history.append(False); return []

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 130)
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vlines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vk)
        hlines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, hk)
        combined = cv2.bitwise_or(vlines, hlines)
        cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        rh, rw = roi.shape[:2]; roi_area = rh * rw; pw = pr - pl
        doors = []

        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < 10 or h < 10: continue
            ar = (w * h) / roi_area
            asp = h / max(w, 1)

            # TIGHTENED size filter
            if ar < 0.12 or ar > 0.50: continue
            if w < 70 or h < 100: continue
            if w < pw * 0.28: continue

            mg = max(5, w // 10)
            evidence = 0

            # Evidence 1: door-like aspect ratio (TIGHTENED)
            if 1.5 < asp < 3.5: evidence += 1

            # Evidence 2: vertical jambs on both sides (STRICTER density)
            ld = np.sum(vlines[y:y+h, max(0,x):x+mg] > 0) / max(1, h*mg)
            rd = np.sum(vlines[y:y+h, max(0,x+w-mg):x+w] > 0) / max(1, h*mg)
            if ld > 0.06 and rd > 0.06: evidence += 1

            # Evidence 3: top header
            td = np.sum(hlines[max(0,y):y+mg, x:x+w] > 0) / max(1, mg*w)
            if td > 0.04: evidence += 1

            # Evidence 4: colour contrast (RAISED threshold from 7 to 12)
            interior = gray[y+mg:y+h-mg, x+mg:x+w-mg]
            if interior.size > 0:
                im = float(np.mean(interior))
                samples = []
                el = gray[y:y+h, max(0, x-w//3):x]
                er = gray[y:y+h, min(rw, x+w):min(rw, x+w+w//3)]
                if el.size > 0: samples.append(float(np.mean(el)))
                if er.size > 0: samples.append(float(np.mean(er)))
                if samples and abs(im - np.mean(samples)) > 12: evidence += 1

            # REQUIRE 3 of 4 (was 2 — caused false doors everywhere)
            if evidence >= 3:
                doors.append((x + pl, y, x + pl + w, y + h))

        self.history.append(len(doors) > 0)
        # Lower confirm: 3 of 10 frames (real doors persist)
        if sum(self.history) >= 3 and doors: return doors[:1]
        return []


# ═══════════════════════════════════════════════════════════
#  UNKNOWN OBSTACLE DETECTOR  (4-channel — working, no changes)
# ═══════════════════════════════════════════════════════════
class UnknownObstacleDetector:
    def __init__(self):
        hl = CFG.get("unknown_history_len", 10)
        self.hist_a = deque(maxlen=hl); self.hist_b = deque(maxlen=hl)
        self.hist_c = deque(maxlen=hl); self.hist_d = deque(maxlen=hl)
        self.loc_history = deque(maxlen=hl)
        self.frame_area = CFG["frame_w"] * CFG["frame_h"]
        self._floor_samples = deque(maxlen=80); self._floor_baseline = None
        self._floor_ready = False; self._frame_count = 0
        self._init_samples = deque(maxlen=10); self._init_baseline = None

    def _channel_a(self, frame, pl, pr, known_boxes):
        H, W = frame.shape[:2]; roi_y1 = H // 3
        roi = frame[roi_y1:H, pl:pr]
        if roi.size == 0: return False, None, 0, 0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blur, 35, 110)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edges, kern, iterations=2)
        cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rh, rw = roi.shape[:2]; roi_area = rh * rw; min_area = 0.05 * roi_area
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c); area = w * h
            if area < min_area: continue
            if not (h > rh * 0.25 or (w > rw * 0.35 and h > rh * 0.12)): continue
            big_object = area > 0.15 * roi_area
            if not big_object:
                region = edges[y:y+h, x:x+w]
                if np.sum(region > 0) / max(1, region.size) < 0.05: continue
                obj_mean = float(np.mean(gray[y:y+h, x:x+w])); samples = []
                below = gray[min(y+h, rh-1):min(y+h+h//3, rh), x:x+w]
                if below.size > 30: samples.append(float(np.mean(below)))
                left = gray[y:y+h, max(0, x-w//3):x]
                if left.size > 30: samples.append(float(np.mean(left)))
                right = gray[y:y+h, min(x+w, rw):min(x+w+w//3, rw)]
                if right.size > 30: samples.append(float(np.mean(right)))
                if samples and abs(obj_mean - np.mean(samples)) < 5: continue
            ax1, ay1 = x+pl, y+roi_y1; ax2, ay2 = ax1+w, ay1+h; overlap = False
            for kx1,ky1,kx2,ky2 in known_boxes:
                ix = max(0, min(ax2,kx2)-max(ax1,kx1)); iy = max(0, min(ay2,ky2)-max(ay1,ky1))
                if ix*iy > 0.25*area: overlap = True; break
            if overlap: continue
            rel_y = (y+h/2)/rh; cat = "very_close" if rel_y>0.65 else "close" if rel_y>0.40 else "medium"
            return True, cat, x+w//2, y+h//2
        return False, None, 0, 0

    def _channel_b(self, depth_map, pl, pr, known_boxes):
        if depth_map is None: return False, None
        H, W = depth_map.shape; roi_y1 = H//3; path = depth_map[roi_y1:H, pl:pr]
        if path.size == 0: return False, None
        rh, rw = path.shape
        mid = path[int(rh*0.40):int(rh*0.60), :]; vm = mid[mid > 0]
        if vm.size > 30:
            self._floor_samples.append(float(np.percentile(vm, 30)))
            if len(self._floor_samples) >= 3:
                self._floor_baseline = float(np.median(list(self._floor_samples))); self._floor_ready = True
        if not self._floor_ready: return False, None
        bl = self._floor_baseline; ch = max(1, rh//4); cw = max(1, rw//3)
        for gy in range(4):
            for gx in range(3):
                cy1,cx1 = gy*ch, gx*cw; cy2,cx2 = min(cy1+ch,rh), min(cx1+cw,rw)
                cell = path[cy1:cy2, cx1:cx2]; v = cell[cell>0]
                if v.size<20: continue
                cm = float(np.median(v))
                if cm < bl * 1.30: continue
                acx,acy = pl+cx1+cw//2, roi_y1+cy1+ch//2; hw,hh = cw//2, ch//2; skip = False
                for kx1,ky1,kx2,ky2 in known_boxes:
                    if acx-hw<kx2 and acx+hw>kx1 and acy-hh<ky2 and acy+hh>ky1: skip=True; break
                if skip: continue
                r = cm/bl; cat = "very_close" if r>2.2 else "close" if r>1.6 else "medium"
                return True, cat
        return False, None

    def _channel_c(self, depth_map, pl, pr, known_boxes):
        if depth_map is None: return False, None
        H, W = depth_map.shape; roi_y1 = H//3; path = depth_map[roi_y1:H, pl:pr]
        if path.size == 0: return False, None
        rh, rw = path.shape
        upper = path[:rh//3, :]; lower = path[2*rh//3:, :]
        uv = upper[upper>0]; lv = lower[lower>0]
        if uv.size<50 or lv.size<50: return False, None
        um = float(np.median(uv)); lm = float(np.median(lv))
        if lm < 1.0: return False, None
        r = um / lm
        if r < 1.4: return False, None
        ccx = (pl+pr)//2; ccy = roi_y1+rh//3
        for kx1,ky1,kx2,ky2 in known_boxes:
            if kx1<ccx<kx2 and ky1<ccy<ky2: return False, None
        cat = "very_close" if r>2.5 else "close" if r>1.8 else "medium"
        return True, cat

    def _channel_d(self, depth_map, pl, pr, known_boxes):
        if depth_map is None: return False, None
        H, W = depth_map.shape; centre = depth_map[H//3:H, pl:pr]
        if centre.size == 0: return False, None
        v = centre[centre>0]
        if v.size < 100: return False, None
        avg = float(np.mean(v)); self._frame_count += 1
        if self._frame_count <= 15:
            self._init_samples.append(avg)
            if len(self._init_samples) >= 5: self._init_baseline = float(np.percentile(list(self._init_samples), 30))
            return False, None
        if self._init_baseline is None: return False, None
        r = avg / max(1.0, self._init_baseline)
        if r < 1.8: return False, None
        cx = (pl+pr)//2; cy = (H//3+H)//2
        for kx1,ky1,kx2,ky2 in known_boxes:
            if kx1<cx<kx2 and ky1<cy<ky2: return False, None
        cat = "very_close" if r>3.0 else "close" if r>2.2 else "medium"
        return True, cat

    def _spatial_ok(self, cx, cy):
        if len(self.loc_history) < 2: return True
        recent = list(self.loc_history)[-4:]
        return math.hypot(cx-np.mean([p[0] for p in recent]), cy-np.mean([p[1] for p in recent])) < 90

    def detect(self, frame, pl, pr, known_boxes, depth_map=None):
        a_f, a_c, acx, acy = self._channel_a(frame, pl, pr, known_boxes); self.hist_a.append(a_f)
        if a_f: self.loc_history.append((acx, acy))
        b_f, b_c = self._channel_b(depth_map, pl, pr, known_boxes); self.hist_b.append(b_f)
        c_f, c_c = self._channel_c(depth_map, pl, pr, known_boxes); self.hist_c.append(c_f)
        d_f, d_c = self._channel_d(depth_map, pl, pr, known_boxes); self.hist_d.append(d_f)
        need = CFG.get("unknown_confirm_frames", 5); nd = max(3, need-2)
        if sum(self.hist_a)>=need and a_f and self._spatial_ok(acx,acy): return True, a_c
        if sum(self.hist_b)>=nd and b_f: return True, b_c
        if sum(self.hist_c)>=nd and c_f: return True, c_c
        if sum(self.hist_d)>=nd and d_f: return True, d_c
        firing = sum([a_f, b_f, c_f, d_f])
        if firing >= 2:
            cats = [c for c in [a_c,b_c,c_c,d_c] if c]; order = {"very_close":0,"close":1,"medium":2}
            if cats:
                best = min(cats, key=lambda c: order.get(c,3))
                if sum(self.hist_a)+sum(self.hist_b)+sum(self.hist_c)+sum(self.hist_d) >= 3: return True, best
        return False, None