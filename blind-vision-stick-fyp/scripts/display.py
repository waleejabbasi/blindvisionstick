"""
display.py — Frame rendering and visual overlay drawing.
"""

import cv2

from config import DEPTH_ORDER

STATUS_COL = {
    "stop":    (0,   0, 255),
    "danger":  (0,  50, 220),
    "warning": (0, 130, 255),
    "info":    (0, 200, 200),
    "clear":   (0, 200,  60),
}

DEPTH_COL = {
    "very_close": (0,   0, 255),
    "close":      (0, 100, 255),
    "medium":     (0, 200, 180),
    "far":        (0, 200,  60),
}


def draw(frame, obstacles, doors, wall_on, unknown_on,
         dec_type, dec_msg, fps, pl, pr, mode, free_zone):
    out = frame.copy()
    H, W = out.shape[:2]

    # Zone overlay
    ov = out.copy()
    cv2.rectangle(ov, (0,  0), (pl, H), (40, 40, 85), -1)
    cv2.rectangle(ov, (pl, 0), (pr, H), (0,  45,  0), -1)
    cv2.rectangle(ov, (pr, 0), (W,  H), (40, 40, 85), -1)

    if free_zone == "left":
        cv2.rectangle(ov, (0,  0), (pl, H), (0, 90, 0), -1)
    elif free_zone == "right":
        cv2.rectangle(ov, (pr, 0), (W,  H), (0, 90, 0), -1)
    elif free_zone == "all":
        cv2.rectangle(ov, (pl, 0), (pr, H), (0, 70, 0), -1)

    out = cv2.addWeighted(ov, 0.16, out, 0.84, 0)
    cv2.line(out, (pl, 0), (pl, H), (35, 170, 35), 1)
    cv2.line(out, (pr, 0), (pr, H), (35, 170, 35), 1)

    cv2.putText(out, "LEFT",         (max(0, pl // 2 - 28), H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (85, 85, 130), 1)
    cv2.putText(out, "WALKING PATH", (pl + 8, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 170, 40), 1)
    cv2.putText(out, "RIGHT",        (pr + 6, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (85, 85, 130), 1)

    # Obstacle boxes
    for o in obstacles:
        x1, y1, x2, y2 = o['box']
        col   = DEPTH_COL.get(o['depth'], (160, 160, 160))
        thick = 3 if o['priority'] >= 80 else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)

        dm_txt = f"{o['depth_m']:.1f}m" if o['depth_m'] else o['depth']
        lbl    = f"{o['name']}  {dm_txt}  [{o['zone'].upper()}]"

        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        ty = y1 - 6 if y1 > th + 10 else y2 + th + 6
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 5, ty + 3), (0, 0, 0), -1)
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 5, ty + 3), col, 1)
        cv2.putText(out, lbl, (x1 + 3, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        cv2.putText(out, f"{o['conf']:.0%}", (x1 + 3, y2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)

    # Door overlay
    for (x1, y1, x2, y2) in doors:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 190), 2)
        cv2.putText(out, "DOOR", (x1 + 4, y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 190), 2)

    # Wall overlay
    if wall_on:
        cv2.rectangle(out, (pl, 0), (pr, H // 2), (0, 0, 210), 3)
        cv2.putText(out, "!! WALL !!", (pl + 8, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # Unknown obstacle overlay
    if unknown_on:
        cv2.rectangle(out, (pl, H // 3), (pr, H), (0, 140, 255), 2)
        cv2.putText(out, "UNKNOWN OBSTACLE", (pl + 6, H // 3 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)

    # Top status bar
    bcol = STATUS_COL.get(dec_type, (200, 200, 200))
    cv2.rectangle(out, (0, 0), (W, 52), (6, 6, 6), -1)
    cv2.putText(out, dec_msg[:62], (8, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, bcol, 2, cv2.LINE_AA)

    mode_col = (0, 200, 200) if mode == "indoor" else (200, 140, 0)
    cv2.putText(out, mode.upper(), (W - 112, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, mode_col, 1)
    cv2.putText(out, f"FPS:{fps}",       (W - 78, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1)
    cv2.putText(out, f"Obj:{len(obstacles)}", (W - 78, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 120), 1)
    return out