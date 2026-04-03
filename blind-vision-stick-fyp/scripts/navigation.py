"""
navigation.py — Path analysis + navigation decisions.

FIXES:
  1. Side objects → "on your left/right" ONLY, never "stop"
  2. Furniture at medium distance → SUPPRESSED (not collision risk)
  3. Centre overlap 20% for blocking (was 12% — too aggressive)
  4. T6 only for HIGH_DANGER types, not furniture
"""

import math, time
from config import CFG, OBJECTS, DEPTH_ORDER, TYPE_DANGER
from voice import VoiceSystem
from utils import EscalationTracker, ModeDetector


class SafePathAnalyzer:
    def analyze(self, obstacles, frame_w, pl, pr):
        cw = pr - pl
        blocked = {"left": False, "center": False, "right": False}
        for o in obstacles:
            if o["depth"] not in ("very_close", "close", "medium"): continue
            x1, _, x2, _ = o["box"]
            # Left zone
            if x1 < pl and (min(pl, x2) - x1) > max(1, pl) * 0.15:
                blocked["left"] = True
            # Centre zone — RAISED to 20% overlap (was 12%)
            if x2 > pl and x1 < pr:
                ov = min(x2, pr) - max(x1, pl)
                if ov > cw * 0.20:
                    blocked["center"] = True
            # Right zone
            if x2 > pr and (x2 - max(pr, x1)) > max(1, frame_w - pr) * 0.15:
                blocked["right"] = True

        cf, lf, rf = not blocked["center"], not blocked["left"], not blocked["right"]
        if cf and lf and rf: return "all", "path clear, move straight", False
        if blocked["center"]:
            if lf and rf:
                s = "left" if pl >= (frame_w - pr) else "right"
                return s, f"veer slightly {s}, center blocked", True
            if lf: return "left", "move left, obstacle ahead", True
            if rf: return "right", "move right, obstacle ahead", True
            return "none", "stop, path fully blocked", True
        if blocked["left"] and blocked["right"]:
            return "center", "walk straight, obstacles on both sides", False
        if blocked["left"]: return "center", "stay center or right, obstacle on left", False
        if blocked["right"]: return "center", "stay center or left, obstacle on right", False
        return "center", "path clear", False


# Furniture types that should NOT trigger stop/warning at medium distance
FURNITURE = frozenset([
    "chair", "dining table", "couch", "bed", "bench", "refrigerator",
    "toilet", "oven", "sink", "tv", "laptop", "potted plant",
    "backpack", "suitcase", "handbag", "umbrella", "microwave",
    "bottle", "cup", "sports ball",
])


class NavEngine:
    HIGH_DANGER = frozenset(["car","truck","bus","motorcycle","bicycle","person","knife","scissors","dog"])
    VEHICLES = frozenset(["car","truck","bus","motorcycle","bicycle"])

    def __init__(self, voice: VoiceSystem):
        self.voice = voice
        self.last_msg = ""; self.last_level = "info"
        self.last_obj_id = None; self.last_tier = None
        self.clear_since = None; self.clear_said = False
        self.wall_active = False; self.door_active = False; self.unknown_active = False
        self.wall_deact_t = 0.0; self.door_deact_t = 0.0; self.unknown_deact_t = 0.0
        self.safe_path = SafePathAnalyzer()
        self.escalation = EscalationTracker()
        self.mode_det = ModeDetector()
        self.last_clear_guide = 0.0; self._gi = 0
        self._guide = ["Path is clear. Continue walking straight.","All clear ahead. Keep going.",
                        "No obstacles detected. You are on track.","Path clear. Continue forward."]
        self.last_pred = {}

    def _dist(self, m, cat):
        if m is not None:
            if m < 0.8: return "very close, stop"
            if m < 1.5: return f"{m:.1f} meters, slow down"
            if m < 3.0: return f"{m:.1f} meters ahead"
            return f"about {round(m)} meters ahead"
        return {"very_close":"very close, stop","close":"close, slow down","medium":"ahead","far":"far ahead"}.get(cat,"ahead")

    def _loc(self, z):
        return {"left":"on your left","center":"straight ahead","right":"on your right"}.get(z,"ahead")

    def _evasion(self, obs, zone, slight=False):
        lb = any(o["zone"]=="left" and o["depth"] in ("very_close","close") for o in obs)
        rb = any(o["zone"]=="right" and o["depth"] in ("very_close","close") for o in obs)
        p = "veer slightly" if slight else "move"
        if zone == "center":
            if not lb and not rb: return f"{p} left or right"
            if not lb: return f"{p} left"
            if not rb: return f"{p} right"
            return "stop, path blocked"
        if zone == "left": return f"{p} right" if not rb else "slow down and wait"
        if zone == "right": return f"{p} left" if not lb else "slow down and wait"
        return "slow down"

    def _speak_ok(self, o, mode):
        info = OBJECTS.get(o["type"])
        if not info: return True
        _, _, _, md, env, _ = info
        if env != "both":
            if mode == "indoor" and env == "outdoor": return False
            if mode == "outdoor" and env == "indoor": return False
        d = o["depth"]
        if md == "any": return True
        if md == "medium": return d in ("very_close","close","medium")
        return d in ("very_close","close")

    def _score(self, o, traj=None):
        urg = {"very_close":1.0,"close":0.70,"medium":0.35,"far":0.10}.get(o["depth"], 0.2)
        dng = TYPE_DANGER.get(o["type"], 0.3)
        if o["type"] in self.HIGH_DANGER: dng = max(dng, 0.70)
        mv = 0.0
        if traj:
            vx, vy, vz = traj.get_velocity(o["id"])
            mv = min(1.0, math.sqrt(vx**2+vy**2)/80.0)
            if vz < -0.15: mv = min(1.0, mv+0.4)
        s = CFG["weight_distance"]*urg + CFG["weight_type"]*dng + CFG["weight_movement"]*mv
        if o["zone"] == "center": s *= 1.15
        return s

    def _blocker_recent(self, now):
        grace = 2.5
        if self.wall_active or self.door_active or self.unknown_active: return True
        return (now-self.wall_deact_t<grace or now-self.door_deact_t<grace or now-self.unknown_deact_t<grace)

    def _guidance(self):
        if not CFG["continuous_guidance_enabled"]: return
        now = time.time()
        if now - self.last_clear_guide >= CFG["continuous_guidance_interval"]:
            self.voice.say(self._guide[self._gi % len(self._guide)], "info")
            self._gi += 1; self.last_clear_guide = now

    def _predictive(self, sp, traj, pl, pr):
        if not traj: return
        now = time.time()
        for o in sp:
            if o["depth"] not in ("medium","close"): continue
            oid = o["id"]; px,_,pd,appr = traj.predict(oid)
            if not appr or px is None or pd is None: continue
            if not (pl<=px<=pr) or pd>=CFG["predict_alert_dist"]: continue
            if now-self.last_pred.get(oid,0)<6.0: continue
            ev = "veer right" if o["zone"]=="left" else "veer left" if o["zone"]=="right" else "prepare to adjust"
            self.voice.say(f"{o['name'].capitalize()} approaching. {ev.capitalize()}.","warning")
            self.last_pred[oid] = now

    def _say(self, msg, lvl, oid=None, tier=None):
        if oid is not None and oid==self.last_obj_id and tier is not None and tier==self.last_tier and msg==self.last_msg: return
        self.last_msg=msg; self.last_level=lvl; self.last_obj_id=oid; self.last_tier=tier
        self.voice.say(msg, lvl)

    def _is_truly_centre(self, o, pl, pr):
        """Object must have >40% of its width inside the walking path to count as 'truly centre'."""
        x1, _, x2, _ = o["box"]
        obj_w = max(x2 - x1, 1)
        overlap = min(x2, pr) - max(x1, pl)
        return overlap > obj_w * 0.40

    def decide(self, obstacles, wall_info=None, door_info=None,
               unknown_info=None, traj=None, frame_w=640, pl=192, pr=448):
        now = time.time(); mode = self.mode_det.update(obstacles)

        # P1: WALL
        if wall_info and wall_info[0]:
            self.wall_active=True; self.clear_since=self.clear_said=None
            self._say("Wall ahead. Stop and turn around.","urgent",tier="P1")
            return "stop","Wall ahead. Stop and turn around.",mode
        else:
            if self.wall_active: self.wall_deact_t=now
            self.wall_active=False

        # P2: DOOR
        if door_info:
            self.door_active=True; self.clear_since=self.clear_said=None
            self._say("Door ahead. You may pass through.","info",tier="P2")
            return "info","Door ahead. You may pass through.",mode
        else:
            if self.door_active: self.door_deact_t=now
            self.door_active=False

        # P3: UNKNOWN OBSTACLE
        if unknown_info and unknown_info[0]:
            self.unknown_active=True; self.clear_since=self.clear_said=None
            cat = unknown_info[1]
            if cat=="very_close": msg,lvl = "Obstacle ahead. Stop immediately.","urgent"
            elif cat=="close": msg,lvl = "Obstacle ahead. Slow down.","warning"
            else: msg,lvl = "Something ahead. Proceed with caution.","warning"
            self._say(msg,lvl,tier="P3")
            return ("stop" if cat=="very_close" else "warning"),msg,mode
        else:
            if self.unknown_active: self.unknown_deact_t=now
            self.unknown_active=False

        sp = [o for o in obstacles if self._speak_ok(o, mode)]

        # CLEAR
        if not sp:
            if self.clear_since is None: self.clear_since=now
            if self._blocker_recent(now): return "clear","Checking path...",mode
            if now-self.clear_since>=CFG["clear_delay"]:
                if not self.clear_said:
                    self.voice.say("Path is clear. Walk straight.","info"); self.clear_said=True; self.last_clear_guide=now
                self._guidance()
            return "clear","Path is clear.",mode

        self.clear_since=self.clear_said=None
        for o in sp: o["_score"] = self._score(o, traj)
        sp.sort(key=lambda o: -o["_score"])
        fz, psug, cb = self.safe_path.analyze(sp, frame_w, pl, pr)
        self._predictive(sp, traj, pl, pr)

        # T1: VERY CLOSE CENTRE — only if TRULY in centre path
        vc = [o for o in sp if o["zone"]=="center" and o["depth"]=="very_close" and self._is_truly_centre(o, pl, pr)]
        if vc:
            t = vc[0]; a = self._evasion(sp,"center")
            msg = f"Stop! {t['name'].capitalize()} right ahead. {a.capitalize()}."
            self._say(msg,self.escalation.get_level(t["id"],t["depth"],"urgent"),t["id"],"T1")
            return "stop",msg,mode

        # T2: VEHICLE CLOSE (any zone) — vehicles are always dangerous
        vh = [o for o in sp if o["type"] in self.VEHICLES and o["depth"] in ("very_close","close")]
        if vh:
            v = vh[0]; d = self._dist(v["depth_m"],v["depth"])
            msg = f"Danger! {v['name'].capitalize()} {self._loc(v['zone'])}. {d}. Step back."
            self._say(msg,self.escalation.get_level(v["id"],v["depth"],"urgent"),v["id"],"T2")
            return "danger",msg,mode

        # T3: PERSON CLOSE CENTRE
        pc = [o for o in sp if o["type"]=="person" and o["zone"]=="center" and o["depth"] in ("very_close","close") and self._is_truly_centre(o, pl, pr)]
        if pc:
            t = pc[0]; d = self._dist(t["depth_m"],t["depth"]); a = self._evasion(sp,"center",True)
            msg = f"Person ahead. {d}. {a.capitalize()}."
            self._say(msg,self.escalation.get_level(t["id"],t["depth"],"warning"),t["id"],"T3")
            return "warning",msg,mode

        # T3.5: PERSON MEDIUM CENTRE (sitting person etc.)
        pm = [o for o in sp if o["type"]=="person" and o["zone"]=="center" and o["depth"]=="medium" and self._is_truly_centre(o, pl, pr)]
        if pm:
            t = pm[0]; d = self._dist(t["depth_m"],t["depth"]); a = self._evasion(sp,"center",True)
            msg = f"Person ahead. {d}. {a.capitalize()}."
            self._say(msg,"info",t["id"],"T3m")
            return "info",msg,mode

        # T4: CLOSE CENTRE OBSTACLE — only if truly centre (>40% overlap)
        cc = [o for o in sp if o["zone"]=="center" and o["depth"] in ("very_close","close") and self._is_truly_centre(o, pl, pr)]
        if cc:
            t = cc[0]; d = self._dist(t["depth_m"],t["depth"]); a = self._evasion(sp,"center",mode=="indoor")
            msg = f"{t['name'].capitalize()} ahead. {d}. {a.capitalize()}."
            self._say(msg,self.escalation.get_level(t["id"],t["depth"],"warning"),t["id"],"T4")
            return "warning",msg,mode

        # T5: CENTRE BLOCKED, SIDE FREE
        if cb and fz in ("left","right"):
            msg = psug.capitalize()+"."
            self._say(msg,"warning",tier="T5"); return "warning",msg,mode

        # T6: MEDIUM CENTRE — ONLY for HIGH_DANGER types
        # Furniture at medium distance is NOT announced (not collision risk from 2m)
        mc_hp = [o for o in sp if o["zone"]=="center" and o["depth"]=="medium"
                 and o["type"] in self.HIGH_DANGER and self._is_truly_centre(o, pl, pr)]
        if mc_hp:
            t = mc_hp[0]; d = self._dist(t["depth_m"],t["depth"]); a = self._evasion(sp,"center",True)
            msg = f"{t['name'].capitalize()} ahead. {d}. {a.capitalize()}."
            lvl = "warning" if t["type"] in self.VEHICLES else "info"
            self._say(msg,lvl,t["id"],"T6h"); return lvl,msg,mode
        # NOTE: furniture at medium → SUPPRESSED (no T6 for them)

        # T7: SIDE CLOSE — "on your left/right", NEVER "stop"
        lc = [o for o in sp if o["zone"]=="left" and o["depth"] in ("very_close","close")]
        rc = [o for o in sp if o["zone"]=="right" and o["depth"] in ("very_close","close")]
        if lc and rc:
            self._say("Obstacles on both sides. Walk straight carefully.","warning",tier="T7b")
            return "warning","Obstacles on both sides. Walk straight carefully.",mode
        if lc:
            t=lc[0]; d=self._dist(t["depth_m"],t["depth"])
            msg=f"{t['name'].capitalize()} on your left. {d}. Stay right."
            self._say(msg,"info",t["id"],"T7l"); return "info",msg,mode
        if rc:
            t=rc[0]; d=self._dist(t["depth_m"],t["depth"])
            msg=f"{t['name'].capitalize()} on your right. {d}. Stay left."
            self._say(msg,"info",t["id"],"T7r"); return "info",msg,mode

        # T8: PATH SUGGESTION
        if psug and psug not in ("path clear","path clear, move straight"):
            msg = psug.capitalize()+"."; self._say(msg,"info",tier="T8"); return "info",msg,mode

        # T9: FALLBACK — only for close objects truly in path
        close_in_path = [o for o in sp if o["depth"] in ("very_close","close") and self._is_truly_centre(o, pl, pr)]
        if close_in_path:
            t=close_in_path[0]; d=self._dist(t["depth_m"],t["depth"])
            msg=f"{t['name'].capitalize()} {self._loc(t['zone'])}. {d}."
            self._say(msg,"info",t["id"],"T9"); return "info",msg,mode

        return "clear","Path is clear.",mode