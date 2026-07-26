# Modular Real-Time Gaze Deviation Detection System

> **Anti-cheat gaze monitoring for online exams.**
> A double-checking architecture that first learns *your* natural head posture during a short calibration phase, then silently watches for sustained deviations during the exam — flagging only what truly looks wrong, not every innocent glance.

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Architecture & Pipeline](#architecture--pipeline)
3. [Directory Structure](#directory-structure)
4. [Getting Started](#getting-started)
   - [Python Prototypes](#python-prototypes)
   - [React Frontend Module](#react-frontend-module)
5. [Mathematical Guardrails](#mathematical-guardrails)
6. [API Contract](#api-contract)
7. [Configuration Reference](#configuration-reference)

---

## Executive Summary

Traditional proctoring tools flag *any* head movement as suspicious.
This system takes a different approach:

| Conventional Proctoring | This System |
|---|---|
| Generic, one-size-fits-all pose thresholds | Per-user calibrated "safe zone" baseline |
| Flags natural head tilts & monitor angles | Natural posture is learned and excluded |
| Immediate alerts on single-frame deviation | 1.5 s sustained deviation required before alert |
| High false-positive rate | Temporal buffer + double-check filter |

The pipeline runs entirely **client-side** (WebAssembly via MediaPipe) — no raw video is transmitted. Only compact violation metadata hits the server.

---

## Architecture & Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                         CAMERA INPUT                                 │
│           getUserMedia()  ──►  <video> element (640×480)            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ raw frames
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│              MediaPipe Face Mesh  (WASM, client-side)                │
│     468 normalised landmarks extracted per frame at ~30 fps          │
│     computeHeadPose(lms)  →  { pitch °, yaw °, roll ° }             │
└─────────────────────┬────────────────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          │                       │
          ▼                       ▼
┌─────────────────────┐   ┌───────────────────────────────────────────┐
│  PHASE 1            │   │  PHASE 2 — Runtime Verification (loop)    │
│  Calibration        │   │                                           │
│                     │   │  ┌─────────────────────────────────────┐  │
│  9-point grid       │   │  │  STEP 1 — Safe Zone Check           │  │
│  (corners, edges,   │   │  │  pitch ∈ [pitchMin, pitchMax] × τ ? │  │
│   centre)           │   │  │  yaw   ∈ [yawMin,   yawMax]   × τ ? │  │
│                     │   │  │                                     │  │
│  Anti-gaming rules: │   │  │    YES ──► status = NORMAL          │  │
│  • |pitch| ≤ 18°    │   │  │            reset deviation timer    │  │
│  • |yaw|   ≤ 20°    │   │  │                                     │  │
│  • iris 0.20–0.80   │   │  │    NO  ──► STEP 2                   │  │
│  • 30-frame stable  │   │  └──────────────────┬──────────────────┘  │
│    window           │   │                     │                     │
│  • 1-point centre   │   │  ┌──────────────────▼──────────────────┐  │
│    verification     │   │  │  STEP 2 — Temporal Buffer           │  │
│                     │   │  │  Start / increment deviation timer  │  │
│  P10–P90 baseline   │   │  │  elapsed < bufferDurationMs?        │  │
│  + zone ceiling     │   │  │                                     │  │
│  clamp              │   │  │    YES ──► status = EVALUATING      │  │
│         │           │   │  │                                     │  │
│         │ safeZone  │   │  │    NO  ──► STEP 3                   │  │
└─────────┼───────────┘   │  └──────────────────┬──────────────────┘  │
          │               │                     │                     │
          └──────────────►│  ┌──────────────────▼──────────────────┐  │
                          │  │  STEP 3 — Violation Confirmed        │  │
                          │  │  status = FLAGGED                   │  │
                          │  │  onViolationDetected({ pitch, yaw,  │  │
                          │  │    durationSeconds, timestamp })     │  │
                          │  └──────────────────┬──────────────────┘  │
                          └─────────────────────┼─────────────────────┘
                                                │
                                                ▼
                          ┌──────────────────────────────────────────┐
                          │  Django Logging API                      │
                          │  POST /api/exam/<session_id>/violation/  │
                          │  { pitch, yaw, duration, timestamp,      │
                          │    sessionId, userId }                   │
                          └──────────────────────────────────────────┘
```

**τ** = `toleranceMargin` (default `1.10` → ±10% buffer on each bound)

---

## Directory Structure

```
gaze-monitoring-system/
│
├── docs/                              # Knowledge base & research
│   ├── Table_1.docx                   # Feature importance analysis
│   ├── Table_2.docx                   # Model performance benchmarks
│   ├── extracted_text.txt             # Dataset paper extracted notes
│   ├── parsed_html.txt                # Mendeley Data reference (parsed)
│   └── Students suspicious behaviors  # Original Mendeley dataset reference
│       detection dataset …html / zip
│
├── prototypes/                        # Python offline exploration
│   ├── realtime_proctoring.py         # Full OpenCV + MediaPipe proctoring loop
│   │                                  # (calibration state machine, inference,
│   │                                  #  temporal buffer, safe-zone computation)
│   ├── train_model.py                 # Random Forest training on CSV dataset
│   ├── Students …dataset_V1.csv       # Labelled cheating behaviour dataset
│   └── models/                        # Binary ML artefacts & MediaPipe tasks
│       ├── rf_model.pkl               # Trained Random Forest classifier
│       ├── model_columns.pkl          # Feature column order for inference
│       ├── face_landmarker.task       # MediaPipe Face Landmarker (WASM)
│       ├── hand_landmarker.task       # MediaPipe Hand Landmarker (WASM)
│       ├── efficientdet.tflite        # Object detector (phone detection)
│       └── *.onnx / *.caffemodel      # Alternative face detector weights
│
├── frontend/                          # React + Tailwind production module
│   └── src/
│       ├── components/
│       │   └── GazeRuntimeMonitor.jsx # Plug-and-play monitoring component
│       │                              # Props: safeZone, onViolationDetected,
│       │                              #        toleranceMargin, bufferDurationMs
│       └── utils/
│           └── poseMath.js            # Pure JS: pitch/yaw math, safe-zone
│                                      # helpers, anti-gaming validation
│
├── reorganize.ps1                     # PowerShell repo reorganization script
├── reorganize.sh                      # Bash repo reorganization script (WSL)
└── README.md                          # This file
```

---

## Getting Started

### Python Prototypes

The Python module runs a fully offline proctoring loop using OpenCV and
the MediaPipe Tasks API. It is designed for dataset validation, model
iteration, and algorithm prototyping.

#### Prerequisites

```bash
pip install opencv-python mediapipe scikit-learn pandas joblib numpy
```

> **Python 3.10 – 3.12** recommended. MediaPipe Tasks API requires 3.9+.

#### Train the classifier

```bash
cd prototypes
python train_model.py
# Outputs: models/rf_model.pkl, models/model_columns.pkl
```

#### Run the real-time proctoring prototype

```bash
cd prototypes
python realtime_proctoring.py
```

**Controls during runtime:**

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `C` | Re-run calibration (clears existing safe zone) |

**Calibration sequence:**

1. A full-screen 9-point grid appears.
2. Look at each cyan dot and hold steady for ~1 second.
3. Anti-gaming validation runs per frame (pitch/yaw caps, iris check).
4. After all 9 points, a centre-point verification confirms mapping accuracy.
5. The proctoring inference loop begins automatically.

---

### React Frontend Module

The `GazeRuntimeMonitor` component is a drop-in React component for any
web exam platform. It runs MediaPipe Face Mesh in the browser via WebAssembly
and never transmits raw video to a server.

#### Install dependencies

```bash
cd frontend
npm install @mediapipe/face_mesh @mediapipe/camera_utils
```

> Tailwind CSS must already be configured in your project.
> See [tailwindcss.com/docs/installation](https://tailwindcss.com/docs/installation).

#### Import and use

```jsx
// ExamPage.jsx
import GazeRuntimeMonitor from './components/GazeRuntimeMonitor';

const SAFE_ZONE = {
  // Values produced by your calibration phase.
  // Replace with real calibrated bounds in production.
  pitchMin: -8,
  pitchMax:  6,
  yawMin:  -12,
  yawMax:   14,
};

export default function ExamPage({ sessionId, userId }) {
  const handleViolation = async ({ pitch, yaw, durationSeconds, timestamp }) => {
    // Step 3 fires here — post to Django logging API
    await fetch(`/api/exam/${sessionId}/violation/`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id:       sessionId,
        user_id:          userId,
        pitch:            pitch,
        yaw:              yaw,
        duration_seconds: durationSeconds,
        timestamp:        timestamp,
      }),
    });
  };

  return (
    <div className="relative min-h-screen bg-gray-50">
      {/* Monitor sits in a fixed corner — doesn't block exam content */}
      <div className="fixed bottom-4 right-4 z-50">
        <GazeRuntimeMonitor
          safeZone={SAFE_ZONE}
          onViolationDetected={handleViolation}
          toleranceMargin={1.10}   // ±10% buffer on each bound
          bufferDurationMs={1500}  // 1.5 s continuous deviation = alert
        />
      </div>

      {/* Your exam content */}
      <main className="p-8">
        <h1>Exam in Progress</h1>
        {/* … */}
      </main>
    </div>
  );
}
```

#### Component props

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `safeZone` | `object` | **required** | Calibrated bounds `{ pitchMin, pitchMax, yawMin, yawMax }` |
| `onViolationDetected` | `function` | **required** | Called once per sustained deviation event |
| `toleranceMargin` | `number` | `1.10` | Expands each safe zone bound by this multiplier (+10%) |
| `bufferDurationMs` | `number` | `1500` | Continuous ms outside safe zone before triggering |

#### Status states

| Status | Colour | Meaning |
|--------|--------|---------|
| `INITIALIZING` | Gray | MediaPipe WASM loading |
| `NORMAL` | Green | Pitch & yaw within safe zone |
| `EVALUATING` | Amber (pulsing) | Outside safe zone, buffer counting |
| `FLAGGED` | Red | Sustained violation confirmed, callback fired |
| `NO_FACE` | Orange (pulsing) | No face detected in frame |
| `ERROR` | Red | Camera permission denied or init failure |

---

## Mathematical Guardrails

### 1. Biomechanical Hard Caps (Calibration Anti-Gaming)

During calibration, every collected frame is validated against physical
limits that no normal screen-gazing posture can exceed:

| Feature | Hard Cap | Rationale |
|---------|----------|-----------|
| Head pitch | `±18°` | Screen is ≤ 45° from eye level; tilt beyond ±18° is off-screen |
| Head yaw | `±20°` | Screen width subtends < 40° at typical desk distance |
| Iris ratio | `[0.20, 0.80]` | Extreme values indicate eye-socket strain or occlusion |
| Eye-head mismatch | `\|yaw\| > 12° AND iris near centre` | Detects head-turned-but-eyes-forward gaming |

### 2. Percentile Outlier Filtering

Rather than using raw min/max (which are dominated by blink-noise and
momentary outliers), the safe zone is computed from the **P10–P90 percentile
range** of the 30-frame stability window collected per calibration point:

```
safe_zone_pitch = [ P10(pitch_samples), P90(pitch_samples) ]
safe_zone_yaw   = [ P10(yaw_samples),   P90(yaw_samples)   ]
```

Adaptive tolerances are then added:
```
tol_pitch = min(std(pitch) × 2.0,  4.0°)
tol_yaw   = min(std(yaw)   × 2.0,  4.0°)
```

### 3. Zone Ceiling Clamp

Even if calibration data passes all validation, the resulting safe zone
is clipped to physical maximums to prevent an artificially large zone:

| Dimension | Ceiling |
|-----------|---------|
| Gaze X span | ≤ 80% of training width (512 px) |
| Gaze Y span | ≤ 80% of training height (384 px) |
| Yaw range | ≤ 24° total span |
| Pitch range | ≤ 20° total span |

### 4. Temporal Smoothing Buffer

A sliding-window temporal buffer prevents flickering alerts from
momentary distractions (looking at a fly, sneezing, etc.):

```
alert_fires  ← deviation_elapsed_ms ≥ bufferDurationMs (default 1 500 ms)
alert_resets ← any single frame within safe zone resets elapsed to 0
callback_guard ← violated flag prevents duplicate callbacks per event
```

The callback fires **once per sustained event**. It resets only when the
user returns fully inside the safe zone.

---

## API Contract

### `POST /api/exam/<session_id>/violation/`

Sent by the `onViolationDetected` callback whenever a sustained gaze
deviation is confirmed.

**Request**

```http
POST /api/exam/sess_a1b2c3d4/violation/
Authorization: Bearer <jwt_token>
Content-Type: application/json

{
  "session_id":       "sess_a1b2c3d4",
  "user_id":          "usr_xyz789",
  "pitch":            -19.4,
  "yaw":              22.1,
  "duration_seconds": 1.83,
  "timestamp":        "2026-07-26T08:35:12.441Z",
  "safe_zone": {
    "pitch_min": -8.0,
    "pitch_max":  6.0,
    "yaw_min":  -12.0,
    "yaw_max":   14.0
  }
}
```

**Response (201 Created)**

```json
{
  "id":         "vio_00019",
  "session_id": "sess_a1b2c3d4",
  "severity":   "MEDIUM",
  "logged_at":  "2026-07-26T08:35:12.550Z"
}
```

**Severity classification (server-side)**

| Condition | Severity |
|-----------|----------|
| `duration < 2.0 s` | `LOW` |
| `2.0 s ≤ duration < 5.0 s` | `MEDIUM` |
| `duration ≥ 5.0 s` | `HIGH` |

---

## Configuration Reference

All tuneable constants live in two places:

| Constant | File | Default | Description |
|----------|------|---------|-------------|
| `CALIB_MAX_ABS_PITCH` | `poseMath.js` / `realtime_proctoring.py` | `18` | Hard pitch cap during calibration |
| `CALIB_MAX_ABS_YAW` | same | `20` | Hard yaw cap during calibration |
| `STABILITY_WINDOW` | `realtime_proctoring.py` | `30` frames | Consecutive stable frames required |
| `MAX_RETRY_PER_POINT` | same | `3` | Calibration retries before hard fail |
| `bufferDurationMs` | `GazeRuntimeMonitor.jsx` prop | `1500` ms | Sustained deviation before alert |
| `toleranceMargin` | same | `1.10` | Safe zone expansion multiplier |
| `VERIFY_TOLERANCE_PX` | `realtime_proctoring.py` | `90` px | Centre-check max deviation |

---

*Built with MediaPipe Face Mesh · React · Tailwind CSS · Python scikit-learn*
