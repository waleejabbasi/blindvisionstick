"""
depth.py — MiDaS full-frame + calibrated box-area fallback.
Distance: very_close <0.8m, close 0.8-1.5m, medium 1.5-3.0m, far >3.0m
"""
import time, math
import numpy as np, torch, torch.nn.functional as F, cv2
from collections import deque
from config import CFG, DEPTH_AREA_CURVES, get_class_category

class DepthEstimator:
    MIDAS_SCALE=330.0; MIDAS_MIN_DEPTH=0.20; MIDAS_MAX_DEPTH=12.0
    HYSTERESIS={"very_close":(0.0,0.80,0.95),"close":(0.80,1.50,1.70),"medium":(1.50,3.00,3.30),"far":(3.00,99.0,99.0)}

    def __init__(self):
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.frame_area=CFG["frame_w"]*CFG["frame_h"]
        self.cache={}; self.history={}; self.last_cat={}; self.last_pos={}; self.frame_no=0
        self._full_map=None; self._full_map_fn=-9999
        self.model=None; self.transform=None; self.ready=False
        if CFG["use_midas"]: self._load()

    def _load(self):
        try:
            self.model=torch.hub.load("intel-isl/MiDaS","MiDaS_small",trust_repo=True)
            self.model.to(self.device).eval()
            if self.device=="cuda": self.model=self.model.half()
            self.transform=torch.hub.load("intel-isl/MiDaS","transforms").small_transform
            self.ready=True; print(f"  ✅ MiDaS loaded on {self.device.upper()}")
        except Exception as e: print(f"  ⚠  MiDaS unavailable — box-area fallback ({e})")

    def compute_full_depth(self, frame):
        if not self.ready: return None
        if self.frame_no-self._full_map_fn<CFG["depth_interval"]: return self._full_map
        try:
            img=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); inp=self.transform(img).to(self.device)
            if self.device=="cuda": inp=inp.half()
            with torch.no_grad():
                pred=self.model(inp.unsqueeze(0))
                pred=F.interpolate(pred.float().unsqueeze(1),size=frame.shape[:2],mode="bilinear",align_corners=False).squeeze()
            self._full_map=pred.cpu().numpy(); self._full_map_fn=self.frame_no; return self._full_map
        except Exception: return None

    def _midas_box_depth(self, dm, bbox):
        if dm is None: return None
        x1,y1,x2,y2=bbox; H,W=dm.shape; bw,bh=x2-x1,y2-y1; mx,my=int(bw*0.20),int(bh*0.20)
        ix1,iy1=max(0,x1+mx),max(0,y1+my); ix2,iy2=min(W,x2-mx),min(H,y2-my)
        if ix2<=ix1 or iy2<=iy1: ix1,iy1,ix2,iy2=max(0,x1),max(0,y1),min(W,x2),min(H,y2)
        p=dm[iy1:iy2,ix1:ix2]
        if p.size==0: return None
        v=p[p>0]
        if v.size==0: return None
        d=float(np.percentile(v,40))
        if d<1.0: return None
        return float(np.clip(self.MIDAS_SCALE/d,self.MIDAS_MIN_DEPTH,self.MIDAS_MAX_DEPTH))

    def box_depth_category(self, bbox, label="default"):
        x1,y1,x2,y2=bbox; f=(x2-x1)*(y2-y1)/max(1,self.frame_area)
        curve=DEPTH_AREA_CURVES.get(get_class_category(label),DEPTH_AREA_CURVES["default"])
        for t,c in curve:
            if f>=t: return c
        return "far"

    def box_depth_meters(self, bbox, label="default"):
        x1,y1,x2,y2=bbox; f=(x2-x1)*(y2-y1)/max(1,self.frame_area)
        if f<0.001: return 8.0
        ref={"person":1.70,"vehicle":1.50,"furniture":0.80,"small":0.30,"default":0.70}
        r=ref.get(get_class_category(label),0.70)
        return float(np.clip(0.28*r/math.sqrt(f),0.25,10.0))

    def _temporal(self, oid, raw):
        w=CFG.get("depth_temporal_window",4)
        if oid not in self.history: self.history[oid]=deque(maxlen=w)
        self.history[oid].append(raw); readings=list(self.history[oid])
        if len(readings)==1: return raw
        vals=[]
        for i,d in enumerate(readings): vals.extend([d]*(2 if i>=len(readings)-2 else 1))
        return float(np.median(vals))

    def _categorize(self, dm, oid=None):
        prev=self.last_cat.get(oid) if oid else None
        if prev and prev in self.HYSTERESIS:
            lo,_,ex=self.HYSTERESIS[prev]
            if lo<=dm<ex: return prev
        if dm<0.8: c="very_close"
        elif dm<1.5: c="close"
        elif dm<3.0: c="medium"
        else: c="far"
        if oid: self.last_cat[oid]=c
        return c

    def estimate(self, frame, bbox, oid, label="default"):
        self.frame_no+=1; x1,y1,x2,y2=bbox; cx,cy=(x1+x2)//2,(y1+y2)//2
        if oid in self.cache:
            c=self.cache[oid]
            if self.frame_no-c["fn"]<CFG["depth_interval"]:
                prev=self.last_pos.get(oid,(cx,cy))
                if math.hypot(cx-prev[0],cy-prev[1])<25: self.last_pos[oid]=(cx,cy); return c["m"],c["cat"]
        self.last_pos[oid]=(cx,cy); dm=None
        if self.ready: dm=self._midas_box_depth(self.compute_full_depth(frame),bbox)
        if dm is None:
            dm=self.box_depth_meters(bbox,label); cat=self._categorize(dm,oid)
            self.cache[oid]={"m":dm,"cat":cat,"fn":self.frame_no}; return dm,cat
        dm=self._temporal(oid,dm); cat=self._categorize(dm,oid)
        self.cache[oid]={"m":dm,"cat":cat,"fn":self.frame_no}; return dm,cat

    def cleanup(self, keep):
        s=set(keep)
        for store in (self.cache,self.history,self.last_cat,self.last_pos):
            for k in list(store):
                if k not in s: del store[k]