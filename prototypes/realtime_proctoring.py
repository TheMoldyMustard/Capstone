"""
realtime_proctoring.py
======================
AI-powered real-time exam proctoring with:
  • Anti-gaming 9-point calibration with per-frame validation
  • 2-step double-checking inference (Safe Zone → ML → Temporal Buffer)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CALIBRATION ANTI-GAMING RULES (enforced per frame):
  1. Hard caps   – reject frames where |pitch| > 15° or |yaw| > 20°
  2. Stability   – need 30 consecutive clean frames (≈1 s) before recording
  3. Eye-Head    – flag extreme head turn while iris stays near centre
  4. Iris bounds – reject frames where iris ratio < 0.20 or > 0.80
  5. Verification– 1-point centre check after all 9 points; fail → redo
  6. Zone ceiling– safe zone clipped to physical maxima even if data passes

INFERENCE PIPELINE (per frame):
  Step 1  Calibration Filter → NORMAL if within validated safe zone
  Step 2  ML Classifier      → Random Forest if outside safe zone
  Step 3  Temporal Buffer    → alert only after ≥75 % of 50-frame window

Keys: C = recalibrate | Q = quit
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import cv2
import mediapipe as mp
import pandas as pd
import joblib
import numpy as np
import urllib.request
import os
import time
import math
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# ── MediaPipe Tasks API ───────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
ObjectDetector        = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode     = mp.tasks.vision.RunningMode
HandConnections       = mp.tasks.vision.HandLandmarksConnections

# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

TRAIN_W, TRAIN_H = 640, 480
PHONE_LABELS     = {"cell phone"}

MODELS = {
    "models/face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "models/hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "models/efficientdet.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
    ),
}

# 9-point calibration grid (fractions of screen w/h)
CAL_POINTS: List[Tuple[float, float]] = [
    (0.15, 0.15), (0.50, 0.15), (0.85, 0.15),
    (0.15, 0.50), (0.50, 0.50), (0.85, 0.50),
    (0.15, 0.85), (0.50, 0.85), (0.85, 0.85),
]

# ── Calibration timing ───────────────────────────────────────────────────────
CAL_WARMUP_FRAMES   = 30   # discard (eye movement / settling ~1 s)
STABILITY_WINDOW    = 30   # consecutive valid frames needed (~1 s)
RETRY_DISPLAY_FRAMES = 45  # how long to show a retry message
MAX_RETRY_PER_POINT  = 3   # fail whole calibration after N retries on same point

# ── Anti-gaming hard limits (self-consistent scale of compute_head_pose) ─────
CALIB_MAX_ABS_PITCH  = 18.0   # degrees — raised from 15 to allow natural upward monitor angle
CALIB_MAX_ABS_YAW    = 20.0
CALIB_MAX_IRIS_RATIO = 0.80   # extreme eye strain threshold
CALIB_MIN_IRIS_RATIO = 0.20

# Eye-head coordination: flag if large head yaw but iris stays near eye centre
EYE_HEAD_YAW_THRESH    = 12.0  # |yaw| above which we also check iris
EYE_HEAD_IRIS_CENTER   = 0.15  # iris within this of 0.5 = "looking centre"

# Stability thresholds (640×480 pixel units for gaze; same scale for pose)
STABILITY_GAZE_MAX_STD  = 8.0
STABILITY_PITCH_MAX_STD = 3.0
STABILITY_YAW_MAX_STD   = 3.0

# ── Verification (centre check after 9 points) ───────────────────────────────
VERIFY_WARMUP_FRAMES = 20
VERIFY_COLLECT_FRAMES = 45
VERIFY_TOLERANCE_PX   = 90.0  # max median gaze deviation from screen centre

# ── Safe zone computation ─────────────────────────────────────────────────────
CAL_TOLERANCE_STD      = 2.0        # safe zone = [p5,p95] ± N*std
MAX_SAFE_ZONE_GAZE_W   = TRAIN_W * 0.80   # ceiling on gaze span
MAX_SAFE_ZONE_GAZE_H   = TRAIN_H * 0.80
MAX_SAFE_ZONE_YAW_SPAN = 24.0        # ceiling on yaw range (deg)
MAX_SAFE_ZONE_PITCH_SPAN = 20.0

# ── Inference temporal buffer ─────────────────────────────────────────────────
TEMP_WINDOW_FRAMES   = 50
TEMP_ALERT_THRESHOLD = 0.75


# ══════════════════════════════════════════════════════════════════════════════
# Data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GazeSnapshot:
    gaze_x:     float = 0.0   # gazePoint in 640×480 space
    gaze_y:     float = 0.0
    pupil_lx:   float = 0.0
    pupil_ly:   float = 0.0
    pupil_rx:   float = 0.0
    pupil_ry:   float = 0.0
    pitch:      float = 0.0
    yaw:        float = 0.0
    roll:       float = 0.0
    iris_hratio: float = 0.5  # 0=far-left eye, 1=far-right eye
    valid:      bool  = False


@dataclass
class ValidationResult:
    passed: bool
    reason: str = ""


@dataclass
class SafeZoneBaseline:
    gaze_x_min: float; gaze_x_max: float
    gaze_y_min: float; gaze_y_max: float
    pitch_min:  float; pitch_max:  float
    yaw_min:    float; yaw_max:    float
    tol_gx:     float; tol_gy:     float
    tol_p:      float; tol_y:      float

    def in_safe_zone(self, snap: GazeSnapshot) -> bool:
        if not snap.valid:
            return False
        gaze_ok = (
            self.gaze_x_min - self.tol_gx <= snap.gaze_x <= self.gaze_x_max + self.tol_gx
            and
            self.gaze_y_min - self.tol_gy <= snap.gaze_y <= self.gaze_y_max + self.tol_gy
        )
        pose_ok = (
            self.pitch_min - self.tol_p <= snap.pitch <= self.pitch_max + self.tol_p
            and
            self.yaw_min - self.tol_y <= snap.yaw <= self.yaw_max + self.tol_y
        )
        return gaze_ok and pose_ok


# ══════════════════════════════════════════════════════════════════════════════
# Anti-gaming frame validator
# ══════════════════════════════════════════════════════════════════════════════

def validate_calib_frame(snap: GazeSnapshot) -> ValidationResult:
    """
    Run all anti-gaming checks on a single calibration frame.
    Returns ValidationResult(passed=False, reason=...) on any violation.
    """
    if not snap.valid:
        return ValidationResult(False, "No face detected — move into view")

    if abs(snap.pitch) > CALIB_MAX_ABS_PITCH:
        return ValidationResult(False,
            f"Head tilt too extreme ({snap.pitch:+.0f}°) — look straight at the dot")

    if abs(snap.yaw) > CALIB_MAX_ABS_YAW:
        return ValidationResult(False,
            f"Head turned too far ({snap.yaw:+.0f}°) — face the screen directly")

    if snap.iris_hratio < CALIB_MIN_IRIS_RATIO or snap.iris_hratio > CALIB_MAX_IRIS_RATIO:
        return ValidationResult(False,
            "Eye strain detected — relax and look naturally at the dot")

    # Eye-head coordination: large head turn but iris near eye centre = gaming
    if (abs(snap.yaw) > EYE_HEAD_YAW_THRESH
            and abs(snap.iris_hratio - 0.5) < EYE_HEAD_IRIS_CENTER):
        return ValidationResult(False,
            "Head direction doesn't match gaze — look directly at the dot")

    return ValidationResult(True)


def check_stability(buf: deque) -> ValidationResult:
    """Check variance within the stability buffer."""
    gx = np.array([s.gaze_x for s in buf])
    gy = np.array([s.gaze_y for s in buf])
    pt = np.array([s.pitch  for s in buf])
    yw = np.array([s.yaw    for s in buf])

    if np.std(gx) > STABILITY_GAZE_MAX_STD or np.std(gy) > STABILITY_GAZE_MAX_STD:
        return ValidationResult(False, "Gaze unstable — hold still on the dot")
    if np.std(pt) > STABILITY_PITCH_MAX_STD or np.std(yw) > STABILITY_YAW_MAX_STD:
        return ValidationResult(False, "Head movement detected — hold steady")
    return ValidationResult(True)


# ══════════════════════════════════════════════════════════════════════════════
# Calibration Manager (full state machine)
# ══════════════════════════════════════════════════════════════════════════════

class CalibrationManager:
    """
    States per calibration point:
      WARMUP → STABLE_CHECK → (pass) → next point / VERIFY
                            → (fail) → RETRY → WARMUP (or FAILED)

    After all 9 points:
      VERIFY_WARMUP → VERIFY_COLLECT → (pass) → DONE
                                     → (fail) → FAILED
    """

    WARMUP         = "WARMUP"
    STABLE_CHECK   = "STABLE_CHECK"
    RETRY          = "RETRY"
    VERIFY_WARMUP  = "VERIFY_WARMUP"
    VERIFY_COLLECT = "VERIFY_COLLECT"
    DONE           = "DONE"
    FAILED         = "FAILED"

    def __init__(self, frame_w: int, frame_h: int):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._reset_internal()

    def _reset_internal(self):
        self.state        = self.WARMUP
        self.current_pt   = 0
        self.frame_count  = 0
        self.retry_counts = [0] * len(CAL_POINTS)
        self.stability_buf: deque = deque(maxlen=STABILITY_WINDOW)
        self.verify_buf: List[GazeSnapshot] = []
        self.data: List[List[GazeSnapshot]] = [[] for _ in CAL_POINTS]
        self.last_msg     = ""
        self.baseline: Optional[SafeZoneBaseline] = None
        self.done         = False
        self.failed       = False
        self.fail_reason  = ""

    def reset(self, frame_w: int, frame_h: int):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._reset_internal()

    # ── Public feed API ───────────────────────────────────────────────────────

    def feed(self, snap: GazeSnapshot):
        """Call once per frame during calibration."""
        if self.done or self.failed:
            return

        if self.state == self.WARMUP:
            self._handle_warmup()
        elif self.state == self.STABLE_CHECK:
            self._handle_stable_check(snap)
        elif self.state == self.RETRY:
            self._handle_retry()
        elif self.state == self.VERIFY_WARMUP:
            self._handle_verify_warmup()
        elif self.state == self.VERIFY_COLLECT:
            self._handle_verify_collect(snap)

    # ── State handlers ────────────────────────────────────────────────────────

    def _handle_warmup(self):
        self.frame_count += 1
        if self.frame_count >= CAL_WARMUP_FRAMES:
            self.state = self.STABLE_CHECK
            self.frame_count = 0
            self.stability_buf.clear()
            self.last_msg = ""

    def _handle_stable_check(self, snap: GazeSnapshot):
        # Per-frame anti-gaming validation
        val = validate_calib_frame(snap)
        if not val.passed:
            self.stability_buf.clear()   # reset streak on any violation
            self.last_msg = val.reason
            return

        self.stability_buf.append(snap)
        self.last_msg = ""

        # Wait until buffer is full
        if len(self.stability_buf) < STABILITY_WINDOW:
            return

        # Variance check across the full window
        stab = check_stability(self.stability_buf)
        if not stab.passed:
            self.stability_buf.clear()
            self.last_msg = stab.reason
            return

        # ✓ Point accepted
        self.data[self.current_pt] = list(self.stability_buf)
        self._advance_point()

    def _handle_retry(self):
        self.frame_count += 1
        if self.frame_count >= RETRY_DISPLAY_FRAMES:
            self.frame_count = 0
            self.stability_buf.clear()
            self.last_msg = ""
            self.state = self.WARMUP

    def _handle_verify_warmup(self):
        self.frame_count += 1
        if self.frame_count >= VERIFY_WARMUP_FRAMES:
            self.frame_count = 0
            self.verify_buf.clear()
            self.state = self.VERIFY_COLLECT

    def _handle_verify_collect(self, snap: GazeSnapshot):
        if snap.valid:
            self.verify_buf.append(snap)
        self.frame_count += 1
        if self.frame_count >= VERIFY_COLLECT_FRAMES:
            self._finish_verify()

    # ── Point advancement ─────────────────────────────────────────────────────

    def _advance_point(self):
        self.current_pt += 1
        self.stability_buf.clear()
        self.frame_count = 0
        if self.current_pt >= len(CAL_POINTS):
            # All 9 points done → enter verification
            self.state = self.VERIFY_WARMUP
            self.frame_count = 0
            self.verify_buf = []
        else:
            self.state = self.WARMUP

    def _trigger_retry(self, reason: str):
        self.retry_counts[self.current_pt] += 1
        if self.retry_counts[self.current_pt] >= MAX_RETRY_PER_POINT:
            self.failed = True
            self.fail_reason = (
                f"Point {self.current_pt + 1} failed {MAX_RETRY_PER_POINT}×. "
                f"Last reason: {reason}. Press C to restart calibration."
            )
            self.state = self.FAILED
        else:
            retries_left = MAX_RETRY_PER_POINT - self.retry_counts[self.current_pt]
            self.last_msg = (
                f"RETRY ({retries_left} left): {reason}"
            )
            self.state = self.RETRY
            self.frame_count = 0

    # ── Verification finish ───────────────────────────────────────────────────

    def _finish_verify(self):
        if not self.verify_buf:
            self._fail_verify("No face detected during verification.")
            return

        med_x = float(np.median([s.gaze_x for s in self.verify_buf]))
        med_y = float(np.median([s.gaze_y for s in self.verify_buf]))
        cx    = TRAIN_W / 2
        cy    = TRAIN_H / 2
        dist  = math.hypot(med_x - cx, med_y - cy)

        if dist > VERIFY_TOLERANCE_PX:
            self._fail_verify(
                f"Centre check failed — gaze deviated {dist:.0f}px from centre "
                f"(limit {VERIFY_TOLERANCE_PX:.0f}px). Press C to recalibrate."
            )
            return

        # All checks passed — build baseline
        self.baseline = self._build_baseline()
        self.done = True
        self.state = self.DONE
        print(f"Calibration PASSED (centre deviation {dist:.1f}px).")

    def _fail_verify(self, reason: str):
        self.failed = True
        self.fail_reason = reason
        self.state = self.FAILED
        print(f"Calibration FAILED: {reason}")

    # ── Baseline construction ─────────────────────────────────────────────────

    def _build_baseline(self) -> SafeZoneBaseline:
        all_gx, all_gy, all_pitch, all_yaw = [], [], [], []
        for pt_data in self.data:
            for s in pt_data:
                all_gx.append(s.gaze_x)
                all_gy.append(s.gaze_y)
                all_pitch.append(s.pitch)
                all_yaw.append(s.yaw)

        if not all_gx:
            return SafeZoneBaseline(0, TRAIN_W, 0, TRAIN_H,
                                    -10, 10, -10, 10, 30, 30, 5, 5)

        gx_arr, gy_arr = np.array(all_gx), np.array(all_gy)
        pt_arr, yw_arr = np.array(all_pitch), np.array(all_yaw)

        # Raw P5/P95 bounds
        raw_gx_min = float(np.percentile(gx_arr, 5))
        raw_gx_max = float(np.percentile(gx_arr, 95))
        raw_gy_min = float(np.percentile(gy_arr, 5))
        raw_gy_max = float(np.percentile(gy_arr, 95))
        raw_pt_min = float(np.percentile(pt_arr, 5))
        raw_pt_max = float(np.percentile(pt_arr, 95))
        raw_yw_min = float(np.percentile(yw_arr, 5))
        raw_yw_max = float(np.percentile(yw_arr, 95))

        # ── SAFE ZONE CEILING ─────────────────────────────────────────────────
        # Clip gaze span to MAX_SAFE_ZONE_GAZE_W / _H
        gx_ctr = (raw_gx_min + raw_gx_max) / 2
        gy_ctr = (raw_gy_min + raw_gy_max) / 2
        gx_span = min(raw_gx_max - raw_gx_min, MAX_SAFE_ZONE_GAZE_W)
        gy_span = min(raw_gy_max - raw_gy_min, MAX_SAFE_ZONE_GAZE_H)

        gaze_x_min = gx_ctr - gx_span / 2
        gaze_x_max = gx_ctr + gx_span / 2
        gaze_y_min = gy_ctr - gy_span / 2
        gaze_y_max = gy_ctr + gy_span / 2

        # Clip pose spans
        pt_ctr  = (raw_pt_min + raw_pt_max) / 2
        yw_ctr  = (raw_yw_min + raw_yw_max) / 2
        pt_span = min(raw_pt_max - raw_pt_min, MAX_SAFE_ZONE_PITCH_SPAN)
        yw_span = min(raw_yw_max - raw_yw_min, MAX_SAFE_ZONE_YAW_SPAN)

        pitch_min = pt_ctr - pt_span / 2
        pitch_max = pt_ctr + pt_span / 2
        yaw_min   = yw_ctr - yw_span / 2
        yaw_max   = yw_ctr + yw_span / 2

        # Adaptive tolerances (capped)
        tol_gx = min(float(np.std(gx_arr)) * CAL_TOLERANCE_STD, gx_span * 0.15)
        tol_gy = min(float(np.std(gy_arr)) * CAL_TOLERANCE_STD, gy_span * 0.15)
        tol_p  = min(float(np.std(pt_arr)) * CAL_TOLERANCE_STD, 4.0)
        tol_y  = min(float(np.std(yw_arr)) * CAL_TOLERANCE_STD, 4.0)

        return SafeZoneBaseline(
            gaze_x_min=gaze_x_min, gaze_x_max=gaze_x_max,
            gaze_y_min=gaze_y_min, gaze_y_max=gaze_y_max,
            pitch_min=pitch_min,   pitch_max=pitch_max,
            yaw_min=yaw_min,       yaw_max=yaw_max,
            tol_gx=tol_gx, tol_gy=tol_gy,
            tol_p=tol_p,   tol_y=tol_y,
        )

    # ── UI helpers ────────────────────────────────────────────────────────────

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        if self.state in (self.VERIFY_WARMUP, self.VERIFY_COLLECT):
            return (len(CAL_POINTS) + self.frame_count /
                    (VERIFY_WARMUP_FRAMES + VERIFY_COLLECT_FRAMES)) / (len(CAL_POINTS) + 1)
        pts_done  = self.current_pt
        frame_frac = (self.frame_count / STABILITY_WINDOW
                      if self.state == self.STABLE_CHECK
                      else self.frame_count / CAL_WARMUP_FRAMES)
        return (pts_done + frame_frac) / len(CAL_POINTS)

    @property
    def stability_fill(self) -> float:
        """0→1 fill of the stability window (used for arc progress)."""
        return len(self.stability_buf) / STABILITY_WINDOW

    def current_target_px(self, scr_w: int, scr_h: int) -> Tuple[int, int]:
        idx = min(self.current_pt, len(CAL_POINTS) - 1)
        fx, fy = CAL_POINTS[idx]
        return int(fx * scr_w), int(fy * scr_h)


# ══════════════════════════════════════════════════════════════════════════════
# Temporal Buffer
# ══════════════════════════════════════════════════════════════════════════════

class TemporalBuffer:
    def __init__(self, window=TEMP_WINDOW_FRAMES, threshold=TEMP_ALERT_THRESHOLD):
        self._buf: deque = deque(maxlen=window)
        self.threshold = threshold

    def update(self, suspicious: bool) -> bool:
        self._buf.append(int(suspicious))
        return self.is_alert

    @property
    def is_alert(self) -> bool:
        return (len(self._buf) >= self._buf.maxlen
                and self.suspicion_rate >= self.threshold)

    @property
    def suspicion_rate(self) -> float:
        return sum(self._buf) / len(self._buf) if self._buf else 0.0

    def reset(self):
        self._buf.clear()


# ══════════════════════════════════════════════════════════════════════════════
# MediaPipe Feature Helpers
# ══════════════════════════════════════════════════════════════════════════════

def download_models():
    for fname, url in MODELS.items():
        if not os.path.exists(fname):
            print(f"  Downloading {fname}...")
            urllib.request.urlretrieve(url, fname)
            print("  Done.")
        else:
            print(f"  Found: {fname}")


def compute_head_pose(landmarks, w: int, h: int) -> Tuple[float, float, float, str]:
    nose  = landmarks[4];  chin  = landmarks[152]
    leye  = landmarks[33]; reye  = landmarks[263]
    cx    = (leye.x + reye.x) / 2
    cy    = (leye.y + reye.y) / 2
    face_h = abs(chin.y - cy) + 1e-6

    yaw   = (nose.x - cx) * 200
    # Neutral offset 0.55: nose sits ~55% of eye-to-chin distance below eye centre.
    # Using 0.55 instead of 0.60 prevents labelling a normal slight-upward monitor
    # angle as 'up'.  Thresholds ±15 give more tolerance than the old ±10.
    pitch = ((nose.y - cy) / face_h - 0.55) * 60
    roll  = math.degrees(math.atan2(reye.y - leye.y, reye.x - leye.x))

    if   yaw   < -15: label = "left"
    elif yaw   >  15: label = "right"
    elif pitch < -15: label = "up"
    elif pitch >  15: label = "down"
    else:             label = "forward"

    return float(pitch), float(yaw), float(roll), label


def compute_gaze(landmarks, w: int, h: int):
    """
    Returns (direction, gaze_x, gaze_y, pl_x, pl_y, pr_x, pr_y, iris_h_ratio).
    iris_h_ratio: 0 = extreme left eye corner, 1 = extreme right eye corner.
    """
    try:
        l_iris  = landmarks[468]; r_iris  = landmarks[473]
        l_left  = landmarks[33];  l_right = landmarks[133]
        r_left  = landmarks[362]; r_right = landmarks[263]

        l_ratio = (l_iris.x - l_left.x)  / (l_right.x - l_left.x  + 1e-6)
        r_ratio = (r_iris.x - r_left.x)  / (r_right.x - r_left.x  + 1e-6)
        h_ratio = (l_ratio + r_ratio) / 2

        l_top    = landmarks[159].y
        l_bottom = landmarks[145].y
        v_ratio  = (l_iris.y - l_top) / (l_bottom - l_top + 1e-6)

        if   h_ratio < 0.35: direction = "left"
        elif h_ratio > 0.65: direction = "right"
        elif v_ratio < 0.35: direction = "up"
        elif v_ratio > 0.65: direction = "down"
        else:                 direction = "center"

        gaze_x = (l_iris.x + r_iris.x) / 2 * w
        gaze_y = (l_iris.y + r_iris.y) / 2 * h

        return (direction, gaze_x, gaze_y,
                l_iris.x * w, l_iris.y * h,
                r_iris.x * w, r_iris.y * h,
                float(h_ratio))
    except (IndexError, ZeroDivisionError):
        return "center", w / 2, h / 2, 0.0, 0.0, 0.0, 0.0, 0.5


def build_ml_features(lms, hand_res, phone_found, phone_bbox, phone_conf,
                      no_of_face, hand_count, w, h) -> dict:
    feat = {
        'face_present': 1,       'no_of_face': no_of_face,
        'face_x': 0.0,           'face_y': 0.0,
        'face_w': 0.0,           'face_h': 0.0,
        'left_eye_x': 0.0,       'left_eye_y': 0.0,
        'right_eye_x': 0.0,      'right_eye_y': 0.0,
        'nose_tip_x': 0.0,       'nose_tip_y': 0.0,
        'mouth_x': 0.0,          'mouth_y': 0.0,
        'face_conf': 90.0,       'hand_count': hand_count,
        'left_hand_x': 0.0,      'left_hand_y': 0.0,
        'right_hand_x': 0.0,     'right_hand_y': 0.0,
        'hand_obj_interaction': 0,
        'head_pitch': 0.0,       'head_yaw': 0.0,   'head_roll': 0.0,
        'phone_present': int(phone_found),
        'phone_loc_x': 0.0,      'phone_loc_y': 0.0,'phone_conf': 0.0,
        'gaze_on_script': 1,
        'gazePoint_x': TRAIN_W/2, 'gazePoint_y': TRAIN_H/2,
        'pupil_left_x': 0.0,     'pupil_left_y': 0.0,
        'pupil_right_x': 0.0,    'pupil_right_y': 0.0,
        'head_pose_forward': 1,  'head_pose_left': 0, 'head_pose_right': 0,
        'head_pose_up': 0,       'head_pose_down': 0,
        'gaze_direction_center': 1, 'gaze_direction_left': 0,
        'gaze_direction_right': 0,  'gaze_direction_up': 0,
        'gaze_direction_down': 0,
        'gaze_direction_bottom_right': 0,
        'gaze_direction_top_left': 0, 'gaze_direction_top_right': 0,
    }
    if lms:
        xs = [lm.x for lm in lms]; ys = [lm.y for lm in lms]
        feat.update({
            'face_x': min(xs)*TRAIN_W, 'face_y': min(ys)*TRAIN_H,
            'face_w': (max(xs)-min(xs))*TRAIN_W,
            'face_h': (max(ys)-min(ys))*TRAIN_H,
        })
        feat['left_eye_x']  = lms[33].x  * TRAIN_W
        feat['left_eye_y']  = lms[33].y  * TRAIN_H
        feat['right_eye_x'] = lms[263].x * TRAIN_W
        feat['right_eye_y'] = lms[263].y * TRAIN_H
        feat['nose_tip_x']  = lms[4].x   * TRAIN_W
        feat['nose_tip_y']  = lms[4].y   * TRAIN_H
        feat['mouth_x']     = lms[13].x  * TRAIN_W
        feat['mouth_y']     = lms[13].y  * TRAIN_H

        _, _, _, pose_label = compute_head_pose(lms, w, h)
        for k in ['head_pose_forward','head_pose_left','head_pose_right',
                  'head_pose_up','head_pose_down']:
            feat[k] = 0
        feat[f'head_pose_{pose_label}'] = 1

        gaze_dir, gx, gy, plx, ply, prx, pry, _ = compute_gaze(lms, w, h)
        feat.update({
            'gazePoint_x':   gx/w*TRAIN_W, 'gazePoint_y':   gy/h*TRAIN_H,
            'pupil_left_x':  plx/w*TRAIN_W,'pupil_left_y':  ply/h*TRAIN_H,
            'pupil_right_x': prx/w*TRAIN_W,'pupil_right_y': pry/h*TRAIN_H,
            'gaze_on_script': 1 if gaze_dir == "center" else 0,
        })
        for k in ['gaze_direction_center','gaze_direction_left','gaze_direction_right',
                  'gaze_direction_up','gaze_direction_down','gaze_direction_bottom_right',
                  'gaze_direction_top_left','gaze_direction_top_right']:
            feat[k] = 0
        gk = f'gaze_direction_{gaze_dir}'
        if gk in feat:
            feat[gk] = 1

    if hand_res and hand_res.hand_landmarks:
        for i, hlms in enumerate(hand_res.hand_landmarks):
            if i == 0:
                feat['right_hand_x'] = hlms[0].x
                feat['right_hand_y'] = hlms[0].y
            elif i == 1:
                feat['left_hand_x'] = hlms[0].x
                feat['left_hand_y'] = hlms[0].y

    if phone_found and phone_bbox:
        feat['phone_loc_x'] = (phone_bbox.origin_x + phone_bbox.width  / 2) / w * TRAIN_W
        feat['phone_loc_y'] = (phone_bbox.origin_y + phone_bbox.height / 2) / h * TRAIN_H
        feat['phone_conf']  = phone_conf * 100

    return feat


def draw_hand_landmarks(image, hand_res, w: int, h: int):
    if not (hand_res and hand_res.hand_landmarks):
        return
    for hlms in hand_res.hand_landmarks:
        for lm in hlms:
            cv2.circle(image, (int(lm.x*w), int(lm.y*h)), 4, (0,255,0), -1)
        for conn in HandConnections.HAND_CONNECTIONS:
            s = hlms[conn.start]; e = hlms[conn.end]
            cv2.line(image, (int(s.x*w),int(s.y*h)), (int(e.x*w),int(e.y*h)),
                     (0,200,100), 2)


# ══════════════════════════════════════════════════════════════════════════════
# Calibration UI  (full-screen canvas)
# ══════════════════════════════════════════════════════════════════════════════

def get_screen_size() -> Tuple[int, int]:
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


def _centred_text(canvas, text: str, y: int, font_scale=0.65,
                  color=(210,210,230), thickness=1):
    sw = canvas.shape[1]
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]
    cv2.putText(canvas, text, ((sw-tw)//2, y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def draw_calibration_fullscreen(canvas: np.ndarray,
                                webcam_frame: np.ndarray,
                                cal: CalibrationManager,
                                snap: GazeSnapshot,
                                scr_w: int, scr_h: int):
    t = time.time()
    canvas[:] = (12, 14, 18)

    # ── PiP webcam (bottom-left) ──────────────────────────────────────────────
    pip_w = scr_w // 5
    pip_h = int(pip_w * webcam_frame.shape[0] / webcam_frame.shape[1])
    pip   = cv2.resize(webcam_frame, (pip_w, pip_h))
    pad   = 16
    py1, py2 = scr_h - pip_h - pad, scr_h - pad
    px1, px2 = pad, pad + pip_w
    cv2.rectangle(canvas, (px1-2, py1-2), (px2+2, py2+2), (60,60,60), 2)
    canvas[py1:py2, px1:px2] = pip
    face_txt = "Face OK" if snap.valid else "No Face"
    face_col = (50,220,80) if snap.valid else (50,50,240)
    cv2.putText(canvas, face_txt, (px1, py1-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, face_col, 1, cv2.LINE_AA)

    # ── Top banner ────────────────────────────────────────────────────────────
    cv2.rectangle(canvas, (0,0), (scr_w, 54), (20,20,28), -1)

    if cal.state == cal.FAILED:
        _centred_text(canvas, "CALIBRATION FAILED", 36, 0.80, (50,50,230), 2)
    elif cal.state in (cal.VERIFY_WARMUP, cal.VERIFY_COLLECT):
        _centred_text(canvas,
            "VERIFICATION — Look at the CENTRE dot and hold still", 36, 0.68)
    else:
        total = len(CAL_POINTS)
        _centred_text(canvas,
            f"GAZE CALIBRATION  —  Point {cal.current_pt+1} of {total}  |  "
            "Look at the cyan dot and hold still", 36, 0.68)

    # ── Status / message area (below banner) ──────────────────────────────────
    msg_y = 100
    if cal.state == cal.FAILED:
        lines = cal.fail_reason.split(". ")
        for i, ln in enumerate(lines):
            _centred_text(canvas, ln, msg_y + i * 32, 0.58, (80,80,240))
        _centred_text(canvas, "Press  C  to restart calibration",
                      msg_y + len(lines) * 32 + 20, 0.60, (180,180,180))

    elif cal.state == cal.RETRY:
        _centred_text(canvas, cal.last_msg, msg_y, 0.62, (50,80,240))
        secs_left = (RETRY_DISPLAY_FRAMES - cal.frame_count) // 30 + 1
        _centred_text(canvas, f"Retrying in {secs_left}s…",
                      msg_y + 36, 0.55, (150,150,150))

    elif cal.last_msg:
        _centred_text(canvas, cal.last_msg, msg_y, 0.60, (50,100,240))

    # ── Completed dots ────────────────────────────────────────────────────────
    for i, (fx, fy) in enumerate(CAL_POINTS):
        px, py = int(fx*scr_w), int(fy*scr_h)
        if i < cal.current_pt:
            cv2.circle(canvas, (px,py), 12, (30,160,30), -1)
            cv2.circle(canvas, (px,py), 18, (30,100,30), 2)
        elif i > cal.current_pt:
            cv2.circle(canvas, (px,py), 6, (50,50,50), -1)

    # ── Active target (or verification centre) ────────────────────────────────
    is_verify = cal.state in (cal.VERIFY_WARMUP, cal.VERIFY_COLLECT)
    if not cal.done and not cal.failed and cal.state != cal.RETRY:
        if is_verify:
            tx, ty = scr_w // 2, scr_h // 2
        else:
            tx, ty = cal.current_target_px(scr_w, scr_h)

        # Pulsing outer ring
        pulse_r = int(28 + 9 * math.sin(t * 5.5))
        cv2.circle(canvas, (tx,ty), pulse_r, (255,255,255), 2)
        cv2.circle(canvas, (tx,ty), pulse_r+14, (70,70,70), 1)

        # Cyan dot
        dot_col = (0,200,255) if not is_verify else (0,255,180)
        cv2.circle(canvas, (tx,ty), 13, dot_col, -1)

        # Arc = stability progress (not frame progress)
        arc_fill = (cal.stability_fill if cal.state == cal.STABLE_CHECK
                    else (cal.frame_count / VERIFY_COLLECT_FRAMES
                          if cal.state == cal.VERIFY_COLLECT else 0.0))
        arc_col  = (0,230,110) if cal.state == cal.STABLE_CHECK else (0,200,180)
        angle    = int(-90 + 360 * arc_fill)
        cv2.ellipse(canvas, (tx,ty), (42,42), 0, -90, angle, arc_col, 3)

        # Label
        if cal.state == cal.WARMUP:
            msg, col = "LOOK HERE", (190,190,255)
        elif cal.state == cal.STABLE_CHECK:
            if cal.last_msg:
                msg, col = "ADJUST POSITION", (50,100,240)
            else:
                msg, col = "HOLD STEADY", (0,255,130)
        elif is_verify:
            msg, col = "HOLD STEADY — VERIFICATION", (0,255,180)
        else:
            msg, col = "", (255,255,255)

        if msg:
            tw = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0][0]
            cv2.putText(canvas, msg, (tx-tw//2, ty+72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 1, cv2.LINE_AA)

        # Stability bar (below label)
        bar_w_half = 80
        bx1, bx2 = tx - bar_w_half, tx + bar_w_half
        by = ty + 90
        cv2.rectangle(canvas, (bx1, by), (bx2, by+8), (40,40,40), -1)
        fill = int(bx1 + (bx2-bx1) * arc_fill)
        cv2.rectangle(canvas, (bx1, by), (fill, by+8), arc_col, -1)

    # ── Anti-gaming indicators (bottom-right) ─────────────────────────────────
    if snap.valid and not cal.failed:
        ix = scr_w - 270; iy = scr_h - 160
        labels = [
            (f"Pitch {snap.pitch:+.1f}°",
             abs(snap.pitch) < CALIB_MAX_ABS_PITCH),
            (f"Yaw   {snap.yaw:+.1f}°",
             abs(snap.yaw) < CALIB_MAX_ABS_YAW),
            (f"Iris  {snap.iris_hratio:.2f}",
             CALIB_MIN_IRIS_RATIO <= snap.iris_hratio <= CALIB_MAX_IRIS_RATIO),
        ]
        cv2.rectangle(canvas, (ix-10, iy-24), (scr_w-10, scr_h-10),
                      (22,22,28), -1)
        cv2.putText(canvas, "Validation", (ix, iy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1, cv2.LINE_AA)
        for j, (lbl, ok) in enumerate(labels):
            col = (50,200,50) if ok else (50,50,220)
            sym = "✓" if ok else "✗"
            cv2.putText(canvas, f"{sym} {lbl}", (ix, iy + 24 + j*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # ── Bottom progress bar ───────────────────────────────────────────────────
    bar_fill = int(scr_w * cal.progress)
    cv2.rectangle(canvas, (0, scr_h-7), (scr_w, scr_h), (30,30,30), -1)
    cv2.rectangle(canvas, (0, scr_h-7), (bar_fill, scr_h), (0,200,80), -1)
    pct = f"{cal.progress*100:.0f}%"
    cv2.putText(canvas, pct, (scr_w-46, scr_h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100,100,100), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
# Inference HUD  (bottom bar)
# ══════════════════════════════════════════════════════════════════════════════

def draw_inference_hud(frame, status, color, prob, suspicion_rate,
                       in_safe_zone, pose_disp, gaze_disp,
                       no_face, hands, phone, reason):
    h, w = frame.shape[:2]
    BAR_H   = 108
    bar_top = h - BAR_H

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, bar_top), (w, h), (18,18,18), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Status pill
    pill_col = (0,0,200) if "Cheat" in status else (0,140,0)
    cv2.rectangle(frame, (10, bar_top+8), (300, bar_top+54), pill_col, -1)
    cv2.putText(frame, status, (18, bar_top+38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255,255,255), 2, cv2.LINE_AA)

    # ML confidence bar
    bx1,by1,bx2,by2 = 10, bar_top+62, 300, bar_top+78
    cv2.rectangle(frame, (bx1,by1), (bx2,by2), (55,55,55), -1)
    cv2.rectangle(frame, (bx1,by1), (int(bx1+(bx2-bx1)*min(prob,1)),by2), color, -1)
    cv2.putText(frame, f"ML {prob:.0%}", (bx2+6, by2-1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180,180,180), 1, cv2.LINE_AA)

    # Alert buffer bar
    bx1b,by1b,bx2b,by2b = 10, bar_top+84, 300, bar_top+97
    cv2.rectangle(frame, (bx1b,by1b), (bx2b,by2b), (40,40,40), -1)
    sr_col = (0,80,200) if suspicion_rate<0.5 else \
             (0,165,255) if suspicion_rate<TEMP_ALERT_THRESHOLD else (0,0,220)
    cv2.rectangle(frame, (bx1b,by1b),
                  (int(bx1b+(bx2b-bx1b)*suspicion_rate), by2b), sr_col, -1)
    cv2.putText(frame, f"Alert {suspicion_rate:.0%}", (bx2b+6, by2b-1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1, cv2.LINE_AA)

    # Right stats
    rx = max(w-330, 310)
    sz_col = (0,140,0) if in_safe_zone else (0,80,200)
    sz_txt = "In Safe Zone" if in_safe_zone else "Outside Safe Zone"
    cv2.rectangle(frame, (rx, bar_top+8), (w-10, bar_top+34), sz_col, -1)
    cv2.putText(frame, sz_txt, (rx+8, bar_top+27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(frame,
                f"Faces: {no_face}   Hands: {hands}   Phone: {'YES' if phone else 'No'}",
                (rx, bar_top+52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Head: {pose_disp}    Gaze: {gaze_disp}",
                (rx, bar_top+74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1, cv2.LINE_AA)
    if reason:
        cv2.putText(frame, f"! {reason}", (rx, bar_top+97),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0,180,255), 1, cv2.LINE_AA)

    cv2.putText(frame, "C = recalibrate  |  Q = quit",
                (10, h-4), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (80,80,80), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():

    # ── Load ML model ─────────────────────────────────────────────────────────
    try:
        rf_model      = joblib.load("models/rf_model.pkl")
        model_columns = joblib.load("models/model_columns.pkl")
        print("ML model loaded.")
    except FileNotFoundError:
        print("Run train_model.py first.")
        return

    print("Checking MediaPipe model files...")
    download_models()

    # ── MediaPipe detectors ───────────────────────────────────────────────────
    print("Initialising detectors...")
    face_lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=4,
    ))
    hand_lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    ))
    obj_det = ObjectDetector.create_from_options(ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path="models/efficientdet.tflite"),
        running_mode=VisionRunningMode.IMAGE,
        score_threshold=0.4,
    ))

    # ── Webcam ────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        return
    ok, first = cap.read()
    if not ok:
        print("Error: cannot read webcam.")
        return
    frame_h, frame_w = first.shape[:2]

    # ── Pipeline objects ──────────────────────────────────────────────────────
    scr_w, scr_h = get_screen_size()
    cal_canvas   = np.zeros((scr_h, scr_w, 3), dtype=np.uint8)
    cal_mgr      = CalibrationManager(frame_w, frame_h)
    temp_buf     = TemporalBuffer()
    baseline: Optional[SafeZoneBaseline] = None

    CAL_WIN   = "AI Proctoring — Calibration"
    INFER_WIN = "AI Proctoring"

    cv2.namedWindow(CAL_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CAL_WIN, scr_w, scr_h)   # large but user-resizable
    cv2.moveWindow(CAL_WIN, 0, 0)              # anchor to primary monitor top-left

    MODE = "CALIBRATING"
    print(f"Screen: {scr_w}×{scr_h}  |  Webcam: {frame_w}×{frame_h}")
    print("Starting calibration. Follow the dots. Q = quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]

        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_res = face_lm.detect(mp_img)
        hand_res = hand_lm.detect(mp_img)
        obj_res  = obj_det.detect(mp_img)

        # ── Build GazeSnapshot ────────────────────────────────────────────────
        lms: Optional[list] = None
        snap = GazeSnapshot()

        if face_res.face_landmarks:
            lms   = face_res.face_landmarks[0]
            pitch, yaw, roll, pose_label = compute_head_pose(lms, w, h)
            gaze_dir, gx, gy, plx, ply, prx, pry, iris_hr = compute_gaze(lms, w, h)

            snap = GazeSnapshot(
                gaze_x    = gx/w*TRAIN_W, gaze_y    = gy/h*TRAIN_H,
                pupil_lx  = plx/w*TRAIN_W,pupil_ly  = ply/h*TRAIN_H,
                pupil_rx  = prx/w*TRAIN_W,pupil_ry  = pry/h*TRAIN_H,
                pitch     = pitch,         yaw       = yaw,
                roll      = roll,          iris_hratio = iris_hr,
                valid     = True,
            )

            # Face / iris overlays
            xs = [lm.x for lm in lms]; ys = [lm.y for lm in lms]
            cv2.rectangle(frame,
                          (int(min(xs)*w), int(min(ys)*h)),
                          (int(max(xs)*w), int(max(ys)*h)),
                          (180,100,0), 1)
            for idx in [468, 473]:
                try:
                    lm = lms[idx]
                    cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 5, (0,255,255), -1)
                except IndexError:
                    pass

        draw_hand_landmarks(frame, hand_res, w, h)

        # ── Phone detection (always) ──────────────────────────────────────────
        phone_found = False; phone_bbox = None; phone_conf = 0.0
        for det in obj_res.detections:
            lbl = det.categories[0].category_name.lower().strip()
            if lbl in PHONE_LABELS:
                phone_found = True
                phone_bbox  = det.bounding_box
                phone_conf  = det.categories[0].score
                bb = det.bounding_box
                cv2.rectangle(frame,
                              (bb.origin_x, bb.origin_y),
                              (bb.origin_x+bb.width, bb.origin_y+bb.height),
                              (0,0,200), 2)
                cv2.putText(frame, f"Phone {phone_conf:.0%}",
                            (bb.origin_x, bb.origin_y-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,200), 2)
                break

        # ─────────────────────────────────────────────────────────────────────
        # CALIBRATION PHASE
        # ─────────────────────────────────────────────────────────────────────
        if MODE == "CALIBRATING":
            if not cal_mgr.failed:
                cal_mgr.feed(snap)
            draw_calibration_fullscreen(cal_canvas, frame, cal_mgr, snap,
                                        scr_w, scr_h)
            if cal_mgr.done:
                baseline = cal_mgr.baseline
                temp_buf.reset()
                MODE = "INFERRING"
                cv2.destroyWindow(CAL_WIN)
                cv2.namedWindow(INFER_WIN, cv2.WINDOW_NORMAL)
                print("Calibration complete → inference mode.")

            cv2.imshow(CAL_WIN, cal_canvas)
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            if key == ord('c'):
                cal_canvas[:] = 0
                cal_mgr.reset(frame_w, frame_h)
            continue

        # ─────────────────────────────────────────────────────────────────────
        # INFERENCE PHASE
        # ─────────────────────────────────────────────────────────────────────
        no_of_face = len(face_res.face_landmarks) if face_res.face_landmarks else 0
        hand_count = len(hand_res.hand_landmarks) if hand_res.hand_landmarks else 0

        # STEP 1 — Calibration filter
        in_safe_zone = False
        suspicious   = True
        ml_prob      = 0.0
        skipped_ml   = False

        if no_of_face == 0:
            suspicious = True

        elif baseline and baseline.in_safe_zone(snap) and not phone_found:
            in_safe_zone = True
            suspicious   = False
            skipped_ml   = True

        else:
            # STEP 2 — ML Classifier
            feat = build_ml_features(lms, hand_res, phone_found, phone_bbox,
                                     phone_conf, no_of_face, hand_count, w, h)
            pred_df = pd.DataFrame([feat])
            for col in model_columns:
                if col not in pred_df.columns:
                    pred_df[col] = 0
            pred_df = pred_df[model_columns]

            ml_pred = rf_model.predict(pred_df)[0]
            ml_prob = rf_model.predict_proba(pred_df)[0][1]

            # Rule-based overrides
            if phone_found or no_of_face > 1:
                ml_pred = 1; ml_prob = max(ml_prob, 0.88)
            elif (no_of_face == 1 and hand_count == 0 and not phone_found
                  and feat.get('head_pose_forward', 0) == 1
                  and feat.get('gaze_direction_center', 0) == 1):
                ml_pred = 0; ml_prob = min(ml_prob, 0.35)

            suspicious = (ml_pred == 1)

        # STEP 3 — Temporal buffer
        alert = temp_buf.update(suspicious)
        sr    = temp_buf.suspicion_rate

        if alert:
            status    = "⚠ CHEATING ALERT"
            disp_prob = sr
            color     = (0, 0, 220)
        elif suspicious and not in_safe_zone:
            status    = "Suspicious"
            disp_prob = ml_prob if not skipped_ml else 0.6
            color     = (0, 120, 255)
        else:
            status    = "Normal"
            disp_prob = ml_prob if not skipped_ml else 0.1
            color     = (0, 160, 0)

        # Reason
        reason = ""
        if suspicious:
            if no_of_face == 0:      reason = "Missing Face / Looking Away"
            elif no_of_face > 1:     reason = "Multiple Persons Detected"
            elif phone_found:        reason = "Mobile Phone Detected"
            elif hand_count > 0 and not in_safe_zone:
                                     reason = "Suspicious Hand Movements"
            elif not in_safe_zone:   reason = "Gaze / Pose Outside Safe Zone"

        # Labels for HUD
        if lms:
            _, _, _, pose_label = compute_head_pose(lms, w, h)
            gaze_dir2, *_ = compute_gaze(lms, w, h)
            pose_disp = pose_label.title()
            gaze_disp = gaze_dir2.replace('_',' ').title()
        else:
            pose_disp = gaze_disp = "N/A"

        draw_inference_hud(frame, status, color, disp_prob, sr, in_safe_zone,
                           pose_disp, gaze_disp, no_of_face, hand_count,
                           phone_found, reason)

        cv2.imshow(INFER_WIN, frame)
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            cal_canvas[:] = 0
            cal_mgr  = CalibrationManager(frame_w, frame_h)
            temp_buf.reset()
            MODE = "CALIBRATING"
            cv2.destroyWindow(INFER_WIN)
            cv2.namedWindow(CAL_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CAL_WIN, scr_w, scr_h)
            cv2.moveWindow(CAL_WIN, 0, 0)

    face_lm.close()
    hand_lm.close()
    obj_det.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
