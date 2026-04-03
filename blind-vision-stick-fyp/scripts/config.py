"""
config.py — All configuration constants, object database, and depth curves.
"""

CFG = {
    # ── Model ──────────────────────────────────────────────
    "model":            "yolov8s.pt",
    "imgsz":            480,
    "base_conf":        0.32,
    "iou":              0.45,

    # ── Camera ─────────────────────────────────────────────
    "camera_index":     0,
    "frame_w":          640,
    "frame_h":          480,

    # ── Voice ──────────────────────────────────────────────
    "same_meaning_cooldown":    6.0,
    "any_msg_cooldown":         3.0,
    "urgent_override_cooldown": 1.0,
    "clear_delay":              4.0,
    "tts_speed_info":          -1,
    "tts_speed_warning":        1,
    "tts_speed_urgent":         3,

    # ── Continuous guidance ────────────────────────────────
    "continuous_guidance_interval": 7.0,
    "continuous_guidance_enabled":  True,

    # ── Detection quality ──────────────────────────────────
    "min_box_px":       40,
    "confirm_frames":   3,
    "track_dist_px":    100,
    "obstacle_memory":  1.2,

    # ── Path zone ──────────────────────────────────────────
    "path_left_pct":    0.28,
    "path_right_pct":   0.72,

    # ── Depth ──────────────────────────────────────────────
    "depth_interval":        3,
    "use_midas":             True,
    "depth_temporal_window": 5,

    # ── Unknown obstacle detection ─────────────────────────
    "unknown_blocker_enabled":  True,
    "unknown_confirm_frames":   5,
    "unknown_history_len":      8,
    "unknown_min_area_pct":     0.08,
    "unknown_min_height_pct":   0.30,
    "unknown_edge_density_min": 0.15,

    # ── Wall detection ─────────────────────────────────────
    "detect_walls":           True,
    "wall_variance_max":      150,
    "wall_laplacian_max":     40,
    "wall_vertical_edge_min": 0.02,
    "wall_confirm_frames":    7,
    "wall_history_len":       10,

    # ── Door detection ─────────────────────────────────────
    "detect_doors":         True,
    "door_min_aspect":      1.6,
    "door_max_aspect":      3.5,
    "door_min_area_pct":    0.15,
    "door_min_width_pct":   0.30,
    "door_confirm_frames":  5,
    "door_history_len":     7,

    # ── Mode ───────────────────────────────────────────────
    "mode": "auto",

    # ── Trajectory prediction ─────────────────────────────
    "trajectory_frames":  10,
    "predict_seconds":    1.5,
    "predict_alert_dist": 2.5,

    # ── Priority weights ──────────────────────────────────
    "weight_distance": 0.50,
    "weight_type":     0.30,
    "weight_movement": 0.20,

    # ── Escalation ────────────────────────────────────────
    "escalation_window": 5.0,
}

# ── Object database ────────────────────────────────────────
# (spoken_name, priority, announce_sides, min_depth, env, aspect_range)
OBJECTS = {
    "car":           ("car",              100, True,  "medium", "outdoor", (0.4, 1.8)),
    "truck":         ("truck",            100, True,  "medium", "outdoor", (0.3, 1.5)),
    "bus":           ("bus",              100, True,  "medium", "outdoor", (0.3, 2.0)),
    "motorcycle":    ("motorbike",         98, True,  "medium", "outdoor", (0.6, 2.5)),
    "bicycle":       ("bicycle",           92, True,  "medium", "outdoor", (0.6, 2.5)),
    "person":        ("person",            95, True,  "medium", "both",    (1.2, 5.0)),
    "dog":           ("dog",               82, True,  "close",  "both",    (0.3, 2.0)),
    "cat":           ("cat",               55, False, "close",  "both",    (0.3, 2.0)),
    "knife":         ("knife",             90, True,  "close",  "both",    (0.2, 8.0)),
    "scissors":      ("scissors",          85, True,  "close",  "both",    (0.3, 5.0)),
    "traffic light": ("traffic light",     88, False, "close",  "outdoor", (1.5, 5.0)),
    "stop sign":     ("stop sign",         88, False, "close",  "outdoor", (0.7, 1.5)),
    "chair":         ("chair",             75, False, "close",  "indoor",  (0.7, 2.5)),
    "dining table":  ("table",             75, False, "close",  "indoor",  (0.2, 1.0)),
    "couch":         ("couch",             70, False, "close",  "indoor",  (0.3, 1.0)),
    "bed":           ("bed",               65, False, "close",  "indoor",  (0.2, 0.8)),
    "door":          ("door",              80, False, "close",  "indoor",  (1.5, 4.0)),
    "refrigerator":  ("refrigerator",      55, False, "close",  "indoor",  (1.2, 3.5)),
    "sink":          ("sink",              52, False, "close",  "indoor",  (0.4, 1.5)),
    "toilet":        ("toilet",            58, False, "close",  "indoor",  (0.6, 1.8)),
    "oven":          ("oven",              50, False, "close",  "indoor",  (0.6, 1.5)),
    "backpack":      ("backpack",          48, False, "close",  "both",    (0.7, 2.0)),
    "suitcase":      ("suitcase",          50, False, "close",  "both",    (0.6, 1.8)),
    "potted plant":  ("potted plant",      42, False, "close",  "indoor",  (0.5, 3.0)),
    "bench":         ("bench",             58, False, "close",  "both",    (0.3, 1.2)),
    "fire hydrant":  ("fire hydrant",      58, False, "close",  "outdoor", (1.0, 2.5)),
    "tv":            ("television",        38, False, "close",  "indoor",  (0.4, 1.2)),
    "laptop":        ("laptop",            32, False, "close",  "indoor",  (0.3, 1.0)),
    "umbrella":      ("umbrella",          32, False, "close",  "both",    (0.3, 6.0)),
    "handbag":       ("handbag",           28, False, "close",  "both",    (0.5, 1.5)),
    "microwave":     ("microwave",         42, False, "close",  "indoor",  (0.5, 1.2)),
    "bottle":        ("bottle",            22, False, "close",  "both",    (1.5, 6.0)),
    "cup":           ("cup",               18, False, "close",  "indoor",  (0.6, 2.0)),
    "sports ball":   ("ball",              30, False, "close",  "both",    (0.7, 1.4)),
    "skateboard":    ("skateboard",        55, False, "close",  "both",    (0.1, 0.6)),
    "surfboard":     ("surfboard",         45, False, "close",  "both",    (1.5, 8.0)),
    "parking meter": ("parking meter",     60, False, "close",  "outdoor", (2.0, 6.0)),
}

# Per-class confidence thresholds
CLASS_CONF = {
    "person":        0.50,
    "car":           0.48,
    "truck":         0.48,
    "bus":           0.48,
    "motorcycle":    0.45,
    "bicycle":       0.45,
    "dog":           0.44,
    "cat":           0.44,
    "knife":         0.42,
    "door":          0.38,
    "chair":         0.42,
    "dining table":  0.40,
    "couch":         0.45,
    "bed":           0.45,
    "traffic light": 0.46,
    "stop sign":     0.46,
    "refrigerator":  0.42,
    "toilet":        0.42,
    "suitcase":      0.42,
    "backpack":      0.42,
}
DEFAULT_CONF = 0.38

DEPTH_ORDER = {"very_close": 0, "close": 1, "medium": 2, "far": 3}

TYPE_DANGER = {
    "car": 1.0, "truck": 1.0, "bus": 1.0, "motorcycle": 0.95,
    "bicycle": 0.85, "person": 0.90, "dog": 0.75,
    "knife": 0.95, "scissors": 0.80,
}

# Box-area to depth mapping per class category
DEPTH_AREA_CURVES = {
    "person": [
        (0.35, "very_close"), (0.12, "close"), (0.03, "medium"), (0.0, "far")
    ],
    "vehicle": [
        (0.40, "very_close"), (0.15, "close"), (0.04, "medium"), (0.0, "far")
    ],
    "furniture": [
        (0.20, "very_close"), (0.07, "close"), (0.02, "medium"), (0.0, "far")
    ],
    "small": [
        (0.10, "very_close"), (0.04, "close"), (0.01, "medium"), (0.0, "far")
    ],
    "default": [
        (0.25, "very_close"), (0.08, "close"), (0.022, "medium"), (0.0, "far")
    ],
}


def get_class_category(label):
    if label in ("person",):
        return "person"
    if label in ("car", "truck", "bus", "motorcycle", "bicycle"):
        return "vehicle"
    if label in ("chair", "dining table", "couch", "bed", "bench",
                 "refrigerator", "toilet", "oven", "sink"):
        return "furniture"
    if label in ("bottle", "cup", "knife", "scissors", "sports ball",
                 "laptop", "handbag", "backpack"):
        return "small"
    return "default"