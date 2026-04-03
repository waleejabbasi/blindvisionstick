"""
main.py — Entry point.
FIXES: false cat/dog/tv detection, door detection improved.
"""

import cv2, time, math
import numpy as np
import torch
from collections import deque, Counter
from ultralytics import YOLO

from config import CFG, OBJECTS, CLASS_CONF, DEFAULT_CONF, DEPTH_ORDER
from camera import ThreadedCamera
from voice import VoiceSystem
from depth import DepthEstimator
from detectors import WallDetector, DoorDetector, UnknownObstacleDetector
from tracker import Tracker, DetBuffer, ObstacleMemory
from trajectory import TrajectoryTracker
from navigation import NavEngine, SafePathAnalyzer
from display import draw

# RAISED confidence for frequently-confused classes
CONF_OVERRIDE = {
    "cat":         0.62,   # sofa looks like cat to YOLO — need very high conf
    "dog":         0.58,   # dark furniture → dog confusion
    "tv":          0.52,
    "laptop":      0.50,
    "microwave":   0.52,
    "bottle":      0.48,
    "cup":         0.48,
    "sports ball": 0.50,
    "door":        0.32,   # LOWERED — doors are important, accept more
}

# Max allowed box area fraction for small animals
# Real cat/dog at indoor distance fills < 10% of frame
# If "cat" fills 20% of frame, it's actually a couch
MAX_AREA_FRACTION = {
    "cat": 0.10,
    "dog": 0.15,
}


class BlindNav:
    def __init__(self):
        print("=" * 62)
        print("  BLIND NAVIGATION — FYP v9")
        print("=" * 62)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Device : {self.device.upper()}")
        self.voice = VoiceSystem()
        self.depth = DepthEstimator()
        self.tracker = Tracker()
        self.buf = DetBuffer()
        self.memory = ObstacleMemory()
        self.trajectory = TrajectoryTracker()
        self.unknown = UnknownObstacleDetector()
        self.nav = NavEngine(self.voice)
        self.doors = DoorDetector()
        self.walls = WallDetector()
        self.model = None; self.cam = None
        self.fps = 0; self._cnt = 0; self._fps_t = time.time()
        self.dec_type = "clear"; self.dec_msg = "Path is clear."
        self.cur_mode = "outdoor"; self.free_zone = "all"
        self.wall_on = False; self.unknown_on = False

    def _load_model(self):
        print(f"\n  Loading {CFG['model']} ...")
        self.model = YOLO(CFG["model"])
        dummy = np.zeros((CFG["imgsz"], CFG["imgsz"], 3), dtype=np.uint8)
        self.model(dummy, imgsz=CFG["imgsz"], half=(self.device=="cuda"), verbose=False)
        print("  ✅ Model ready")

    def _open_cam(self):
        print(f"\n  Opening camera {CFG['camera_index']} ...")
        self.cam = ThreadedCamera(CFG["camera_index"], CFG["frame_w"], CFG["frame_h"])
        if not self.cam.ok: print("  ❌ Camera failed"); return False
        print("  ✅ Camera ready"); return True

    def _get_conf(self, label):
        if label in CONF_OVERRIDE: return CONF_OVERRIDE[label]
        return CLASS_CONF.get(label, DEFAULT_CONF)

    def _validate_aspect(self, label, bbox):
        info = OBJECTS.get(label)
        if not info: return True
        x1,y1,x2,y2 = bbox; w=max(x2-x1,1); h=max(y2-y1,1); aspect = h/w
        min_a, max_a = info[5]
        if label == "person": return 0.4 <= aspect <= 6.0
        return (min_a * 0.7) <= aspect <= (max_a * 1.3)

    def _reject_false_animal(self, label, bbox, all_detections):
        """
        Reject cat/dog detections that are actually furniture.
        
        Rule 1: If cat/dog box is too large → it's furniture
        Rule 2: If cat/dog box overlaps >50% with a furniture detection → reject
        """
        if label not in ("cat", "dog"):
            return False  # no rejection needed

        x1, y1, x2, y2 = bbox
        box_area = (x2-x1) * (y2-y1)
        frame_area = CFG["frame_w"] * CFG["frame_h"]
        area_frac = box_area / max(1, frame_area)

        # Rule 1: too large for a real cat/dog
        max_frac = MAX_AREA_FRACTION.get(label, 0.15)
        if area_frac > max_frac:
            return True  # REJECT — too big, it's furniture

        # Rule 2: overlaps with furniture detection
        furniture_labels = {"couch", "bed", "chair", "dining table", "bench"}
        for det in all_detections:
            if det["label"] not in furniture_labels:
                continue
            fx1, fy1, fx2, fy2 = det["box"]
            # Calculate overlap
            ix1 = max(x1, fx1); iy1 = max(y1, fy1)
            ix2 = min(x2, fx2); iy2 = min(y2, fy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2-ix1) * (iy2-iy1)
                if inter > box_area * 0.40:
                    return True  # REJECT — overlaps with furniture

        return False  # keep detection

    def _process(self, frame):
        H, W = frame.shape[:2]
        pl = int(W * CFG["path_left_pct"])
        pr = int(W * CFG["path_right_pct"])

        def zone(cx, x1, x2):
            if cx < pl:
                if max(0, min(x2, pr) - pl) > max(x2-x1, 1) * 0.4: return "center"
                return "left"
            elif cx >= pr:
                if max(0, pr - max(x1, pl)) > max(x2-x1, 1) * 0.4: return "center"
                return "right"
            return "center"

        results = self.model(frame, imgsz=CFG["imgsz"], conf=CFG["base_conf"],
                             iou=CFG["iou"], half=(self.device=="cuda"), verbose=False)

        # First pass: collect ALL raw detections for cross-checking
        raw_detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0]); label = self.model.names[cls]; conf = float(box.conf[0])
                if label not in OBJECTS: continue
                if conf < self._get_conf(label): continue
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                bw,bh = x2-x1, y2-y1
                if bw < CFG["min_box_px"] or bh < CFG["min_box_px"]: continue
                if not self._validate_aspect(label, (x1,y1,x2,y2)): continue
                raw_detections.append({"label": label, "conf": conf, "box": (x1,y1,x2,y2)})

        # Second pass: filter and build obstacle list
        this_frame = []; known_boxes = []; yolo_door_boxes = []

        for det in raw_detections:
            label = det["label"]; conf = det["conf"]
            x1,y1,x2,y2 = det["box"]

            # CROSS-CHECK: reject false cat/dog
            if self._reject_false_animal(label, (x1,y1,x2,y2), raw_detections):
                continue

            info = OBJECTS[label]
            spoken, priority, ann_side, min_depth, env, _ = info
            cx = (x1+x2)//2; cy = (y1+y2)//2
            z = zone(cx, x1, x2)
            if z != "center" and not ann_side: continue

            known_boxes.append((x1,y1,x2,y2))
            if label == "door": yolo_door_boxes.append((x1,y1,x2,y2))

            oid = self.tracker.match((x1,y1,x2,y2), label)
            dm, dc = self.depth.estimate(frame, (x1,y1,x2,y2), oid, label)
            self.trajectory.update(oid, cx, cy, dm)
            self.buf.add(oid, z, dc)

            # Very-close bypass confirmation
            if dc == "very_close" or (dm is not None and dm < 0.8): pass
            elif not self.buf.confirmed(oid): continue

            sz, sd = self.buf.stable(oid)
            if sz: z = sz
            if sd: dc = sd
            this_frame.append({'id':oid,'type':label,'name':spoken,'priority':priority,
                               'zone':z,'depth':dc,'depth_m':dm,'box':(x1,y1,x2,y2),'conf':conf,'_score':0.0})

        self.memory.update(this_frame)
        all_obs = self.memory.get_active()
        zp = {"center":0,"left":1,"right":2}
        all_obs.sort(key=lambda o: (zp.get(o['zone'],3),-o['priority'],DEPTH_ORDER.get(o['depth'],9)))
        obstacles = all_obs[:6]

        free_zone, _, _ = self.nav.safe_path.analyze(obstacles, W, pl, pr)
        self.free_zone = free_zone
        center_known = [b for b in known_boxes if pl <= (b[0]+b[2])//2 <= pr]

        depth_map = self.depth.compute_full_depth(frame) if self.depth.ready else None
        unknown_info = (self.unknown.detect(frame, pl, pr, center_known, depth_map=depth_map)
                        if CFG["unknown_blocker_enabled"] else (False, None))
        door_list = (self.doors.detect(frame, pl, pr, yolo_doors=yolo_door_boxes or None)
                     if CFG["detect_doors"] else [])
        self.walls.door_detected_this_frame = len(door_list) > 0
        wall_info = (self.walls.detect(frame, pl, pr) if CFG["detect_walls"] else (False, None))

        self.wall_on = wall_info[0] if wall_info else False
        self.unknown_on = unknown_info[0] if unknown_info else False
        door_info = door_list[0] if door_list else None

        dt, dm_msg, mode = self.nav.decide(obstacles, wall_info=wall_info, door_info=door_info,
                                            unknown_info=unknown_info, traj=self.trajectory, frame_w=W, pl=pl, pr=pr)
        self.dec_type=dt; self.dec_msg=dm_msg; self.cur_mode=mode

        active = [o['id'] for o in obstacles]
        self.depth.cleanup(active); self.buf.cleanup(); self.tracker.cleanup()
        self.trajectory.cleanup(set(active)); self.nav.escalation.cleanup(set(active))
        return obstacles, door_list, pl, pr

    def run(self):
        if not self._open_cam(): return
        self._load_model()
        print("\n" + "=" * 62)
        print("  RUNNING — FYP v9"); print("  Q=quit  R=recalibrate  I=indoor  O=outdoor  A=auto  M=mute")
        print("=" * 62)
        self.voice.say("Navigation system ready. Walk slowly and I will guide you.","info",force=True)
        cv2.namedWindow("Blind Navigation v9", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Blind Navigation v9", 960, 720)

        while True:
            ok, frame = self.cam.read()
            if not ok or frame is None: time.sleep(0.005); continue
            self._cnt += 1; now = time.time()
            if now - self._fps_t >= 1.0: self.fps=self._cnt; self._cnt=0; self._fps_t=now
            obstacles, door_list, pl, pr = self._process(frame)
            disp = draw(frame, obstacles, door_list, self.wall_on, self.unknown_on,
                        self.dec_type, self.dec_msg, self.fps, pl, pr, self.cur_mode, self.free_zone)
            cv2.imshow("Blind Navigation v9", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('r'):
                self.tracker=Tracker();self.buf=DetBuffer();self.memory=ObstacleMemory();self.trajectory=TrajectoryTracker()
                self.voice.say("Recalibrated.","info",force=True)
            elif key==ord('i'): self.nav.mode_det.force("indoor");self.voice.say("Indoor mode.","info",force=True)
            elif key==ord('o'): self.nav.mode_det.force("outdoor");self.voice.say("Outdoor mode.","info",force=True)
            elif key==ord('a'): self.nav.mode_det.force("auto");self.voice.say("Auto mode.","info",force=True)
            elif key==ord('m'): self.voice.muted = not self.voice.muted
            elif key in (ord('+'),ord('=')):
                for k in ("tts_speed_info","tts_speed_warning","tts_speed_urgent"): CFG[k]=min(10,CFG[k]+1)
            elif key==ord('-'):
                for k in ("tts_speed_info","tts_speed_warning","tts_speed_urgent"): CFG[k]=max(-10,CFG[k]-1)
        self.cam.release(); cv2.destroyAllWindows(); self.voice.stop(); print("\n  System stopped.")

if __name__ == "__main__":
    BlindNav().run()