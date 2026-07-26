/**
 * GazeRuntimeMonitor.jsx
 * ──────────────────────
 * A self-contained React component that performs real-time gaze deviation
 * monitoring using MediaPipe Face Mesh during an active proctored session.
 *
 * Props
 * ─────
 * safeZone          {pitchMin, pitchMax, yawMin, yawMax}
 *                   Pre-computed calibration bounds from the earlier calibration phase.
 * onViolationDetected  ({pitch, yaw, durationSeconds, timestamp}) → void
 *                   Fired once per continuous deviation event when bufferDurationMs elapses.
 * toleranceMargin   number (default 1.10)  — expands the safe zone by ±10% of its range.
 * bufferDurationMs  number (default 1500)  — continuous deviation needed before flagging.
 *
 * Dependencies (install via npm)
 * ──────────────────────────────
 *   npm install @mediapipe/face_mesh @mediapipe/camera_utils
 *
 * Tailwind CSS must be configured in your project.
 */

import React, {
  useRef,
  useEffect,
  useState,
  useCallback,
  useMemo,
} from 'react';
import { FaceMesh }  from '@mediapipe/face_mesh';
import { Camera }    from '@mediapipe/camera_utils';

// ─── MediaPipe landmark indices (468-point Face Mesh) ────────────────────────
const LM = {
  NOSE_TIP:   4,
  CHIN:       152,
  LEFT_EYE:   33,    // outer corner
  RIGHT_EYE:  263,   // outer corner
};

// ─── Status enum ─────────────────────────────────────────────────────────────
const STATUS = Object.freeze({
  INITIALIZING: 'INITIALIZING',
  NORMAL:       'NORMAL',
  EVALUATING:   'EVALUATING',
  FLAGGED:      'FLAGGED',
  NO_FACE:      'NO_FACE',
  ERROR:        'ERROR',
});

// ─── Visual config per status ─────────────────────────────────────────────────
const STATUS_UI = {
  [STATUS.INITIALIZING]: {
    label:  'Initializing camera…',
    dot:    'bg-gray-400',
    badge:  'bg-gray-100 text-gray-600 border-gray-300',
    ring:   'ring-gray-300',
  },
  [STATUS.NORMAL]: {
    label:  'In Bounds',
    dot:    'bg-emerald-400',
    badge:  'bg-emerald-50 text-emerald-700 border-emerald-300',
    ring:   'ring-emerald-400',
  },
  [STATUS.EVALUATING]: {
    label:  'Evaluating Deviation…',
    dot:    'bg-amber-400 animate-pulse',
    badge:  'bg-amber-50 text-amber-700 border-amber-300',
    ring:   'ring-amber-400',
  },
  [STATUS.FLAGGED]: {
    label:  'Deviation Flagged',
    dot:    'bg-red-500',
    badge:  'bg-red-50 text-red-700 border-red-400',
    ring:   'ring-red-500',
  },
  [STATUS.NO_FACE]: {
    label:  'No Face Detected',
    dot:    'bg-orange-400 animate-pulse',
    badge:  'bg-orange-50 text-orange-700 border-orange-300',
    ring:   'ring-orange-400',
  },
  [STATUS.ERROR]: {
    label:  'Camera Error',
    dot:    'bg-red-400',
    badge:  'bg-red-50 text-red-600 border-red-300',
    ring:   'ring-red-400',
  },
};

// ─── Head-pose math (matches Python compute_head_pose formula) ────────────────
/**
 * Extracts head pitch and yaw from 468 Face Mesh landmarks.
 * Uses the same neutral offset (0.55) and scale (×60 / ×200) as the Python
 * realtime_proctoring.py backend so safeZone bounds are numerically consistent.
 *
 * @param {Array<{x,y,z}>} lms  Normalised landmark array (values 0–1 in x,y)
 * @returns {{ pitch: number, yaw: number, roll: number }}
 */
function computeHeadPose(lms) {
  const nose  = lms[LM.NOSE_TIP];
  const chin  = lms[LM.CHIN];
  const leye  = lms[LM.LEFT_EYE];
  const reye  = lms[LM.RIGHT_EYE];

  const cx    = (leye.x + reye.x) / 2;
  const cy    = (leye.y + reye.y) / 2;
  const faceH = Math.abs(chin.y - cy) + 1e-6;

  const yaw   = (nose.x - cx) * 200;
  const pitch = ((nose.y - cy) / faceH - 0.55) * 60;
  const roll  = (Math.atan2(reye.y - leye.y, reye.x - leye.x) * 180) / Math.PI;

  return { pitch, yaw, roll };
}

/**
 * Expand a [min, max] interval symmetrically outward from its centre by `margin`.
 * e.g. expandBounds(-5, 10, 1.10) → centre=2.5, half=7.5→8.25 → [-5.75, 10.75]
 * Works correctly for all-negative and mixed-sign ranges.
 */
function expandBounds(min, max, margin) {
  const centre   = (min + max) / 2;
  const halfSpan = ((max - min) / 2) * margin;
  return { lo: centre - halfSpan, hi: centre + halfSpan };
}


// ═════════════════════════════════════════════════════════════════════════════
// Component
// ═════════════════════════════════════════════════════════════════════════════

export default function GazeRuntimeMonitor({
  safeZone,
  onViolationDetected,
  toleranceMargin  = 1.10,
  bufferDurationMs = 1500,
}) {
  // ── Refs (avoid re-render on every frame) ──────────────────────────────────
  const videoRef          = useRef(null);  // hidden video element — keeps stream alive
  const faceMeshRef       = useRef(null);
  const cameraRef         = useRef(null);
  const deviationStartRef = useRef(null);  // Date.now() when deviation began
  const violationFiredRef = useRef(false); // fire callback only once per event
  const mountedRef        = useRef(true);

  // ── State ──────────────────────────────────────────────────────────────────
  const [status,       setStatus]       = useState(STATUS.INITIALIZING);
  const [pose,         setPose]         = useState({ pitch: 0, yaw: 0 });
  const [deviationMs,  setDeviationMs]  = useState(0);
  const [showPip,      setShowPip]      = useState(true);
  const [pipMinimized, setPipMinimized] = useState(false);
  const [cameraError,  setCameraError]  = useState(null);

  // ── Derived: effective bounds with tolerance margin ─────────────────────────
  const bounds = useMemo(() => ({
    pitch: expandBounds(safeZone.pitchMin, safeZone.pitchMax, toleranceMargin),
    yaw:   expandBounds(safeZone.yawMin,   safeZone.yawMax,   toleranceMargin),
  }), [safeZone, toleranceMargin]);

  const isInSafeZone = useCallback(
    (pitch, yaw) =>
      pitch >= bounds.pitch.lo &&
      pitch <= bounds.pitch.hi &&
      yaw   >= bounds.yaw.lo   &&
      yaw   <= bounds.yaw.hi,
    [bounds],
  );

  // ── Per-frame MediaPipe result handler ─────────────────────────────────────
  const onResults = useCallback(
    (results) => {
      if (!mountedRef.current) return;
      const now = Date.now();

      // Step 0 — No face detected
      if (!results.multiFaceLandmarks?.length) {
        deviationStartRef.current = null;
        violationFiredRef.current = false;
        setStatus(STATUS.NO_FACE);
        setDeviationMs(0);
        return;
      }

      const { pitch, yaw } = computeHeadPose(results.multiFaceLandmarks[0]);
      setPose({ pitch: +pitch.toFixed(2), yaw: +yaw.toFixed(2) });

      // Step 1 — Safe zone check
      if (isInSafeZone(pitch, yaw)) {
        deviationStartRef.current = null;
        violationFiredRef.current = false;
        setStatus(STATUS.NORMAL);
        setDeviationMs(0);
        return;
      }

      // Step 2 — Temporal buffer (outside safe zone)
      if (!deviationStartRef.current) {
        deviationStartRef.current = now;
      }
      const elapsed = now - deviationStartRef.current;
      setDeviationMs(elapsed);

      // Step 3 — Violation callback (fires once per sustained event)
      if (elapsed >= bufferDurationMs && !violationFiredRef.current) {
        violationFiredRef.current = true;
        setStatus(STATUS.FLAGGED);
        onViolationDetected?.({
          pitch,
          yaw,
          durationSeconds: +(elapsed / 1000).toFixed(2),
          timestamp:       new Date().toISOString(),
        });
      } else if (!violationFiredRef.current) {
        setStatus(STATUS.EVALUATING);
      }
      // STATUS.FLAGGED persists until the user returns to the safe zone
    },
    [isInSafeZone, bufferDurationMs, onViolationDetected],
  );

  // ── MediaPipe lifecycle ────────────────────────────────────────────────────
  useEffect(() => {
    mountedRef.current = true;
    let localFaceMesh = null;
    let localCamera   = null;

    const init = async () => {
      try {
        localFaceMesh = new FaceMesh({
          locateFile: (file) =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4/${file}`,
        });

        localFaceMesh.setOptions({
          maxNumFaces:            1,
          refineLandmarks:        true,   // enables iris landmarks (478 pts)
          minDetectionConfidence: 0.5,
          minTrackingConfidence:  0.5,
        });

        localFaceMesh.onResults((res) => {
          if (mountedRef.current) onResults(res);
        });

        faceMeshRef.current = localFaceMesh;

        localCamera = new Camera(videoRef.current, {
          onFrame: async () => {
            if (faceMeshRef.current && videoRef.current) {
              await faceMeshRef.current.send({ image: videoRef.current });
            }
          },
          width:  640,
          height: 480,
        });

        await localCamera.start();
        cameraRef.current = localCamera;

        if (mountedRef.current) setStatus(STATUS.NORMAL);
      } catch (err) {
        if (!mountedRef.current) return;

        const isPermission =
          err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError';
        setCameraError(
          isPermission
            ? 'Camera access denied. Please allow camera permissions in your browser and reload.'
            : `Could not start gaze monitor: ${err.message}`,
        );
        setStatus(STATUS.ERROR);
      }
    };

    init();

    // Cleanup — called when component unmounts or onResults identity changes
    return () => {
      mountedRef.current = false;
      try { localCamera?.stop();    } catch (_) { /* ignore */ }
      try { localFaceMesh?.close(); } catch (_) { /* ignore */ }
      cameraRef.current   = null;
      faceMeshRef.current = null;
    };
  }, [onResults]); // onResults is stable (useCallback with stable dep chain)

  // ── Derived display values ─────────────────────────────────────────────────
  const ui             = STATUS_UI[status];
  const bufferPct      = Math.min((deviationMs / bufferDurationMs) * 100, 100);
  const showBuffer     = status === STATUS.EVALUATING || status === STATUS.FLAGGED;
  const isPinging      = status === STATUS.EVALUATING || status === STATUS.NO_FACE;

  // ──────────────────────────────────────────────────────────────────────────
  // Render
  // ──────────────────────────────────────────────────────────────────────────
  return (
    <div className="font-sans select-none w-full max-w-sm space-y-2">

      {/* Hidden video that keeps the MediaPipe camera stream alive */}
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="absolute opacity-0 pointer-events-none w-0 h-0"
        aria-hidden="true"
      />

      {/* ── Status card ──────────────────────────────────────────────────── */}
      <div
        className={`
          flex items-center gap-3 px-4 py-3 bg-white border rounded-2xl shadow-sm
          ring-2 transition-all duration-300 ${ui.ring}
        `}
        role="status"
        aria-live="polite"
        aria-label={`Gaze monitor: ${ui.label}`}
      >
        {/* Animated dot */}
        <span className="relative flex h-3 w-3 shrink-0" aria-hidden="true">
          {isPinging && (
            <span
              className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-60 ${ui.dot.replace('animate-pulse', '').trim()}`}
            />
          )}
          <span className={`relative inline-flex rounded-full h-3 w-3 ${ui.dot}`} />
        </span>

        {/* Status label badge */}
        <span className={`text-sm font-semibold px-2.5 py-0.5 rounded-full border ${ui.badge}`}>
          {ui.label}
        </span>

        {/* Live pitch / yaw readout */}
        {status !== STATUS.INITIALIZING && status !== STATUS.ERROR && (
          <div className="flex gap-3 text-[11px] font-mono text-gray-400 tabular-nums ml-1">
            <span title="Pitch (up/down tilt)">
              P:&nbsp;<span className="text-gray-600 font-medium">
                {pose.pitch >= 0 ? '+' : ''}{pose.pitch}°
              </span>
            </span>
            <span title="Yaw (left/right turn)">
              Y:&nbsp;<span className="text-gray-600 font-medium">
                {pose.yaw >= 0 ? '+' : ''}{pose.yaw}°
              </span>
            </span>
          </div>
        )}

        {/* Spacer */}
        <div className="flex-1" />

        {/* Safe zone bounds hint */}
        {status !== STATUS.ERROR && (
          <div className="hidden sm:flex flex-col text-[9px] font-mono text-gray-300 leading-snug text-right">
            <span>P [{bounds.pitch.lo.toFixed(1)}, {bounds.pitch.hi.toFixed(1)}]</span>
            <span>Y [{bounds.yaw.lo.toFixed(1)},  {bounds.yaw.hi.toFixed(1)}]</span>
          </div>
        )}

        {/* PiP toggle */}
        <button
          onClick={() => setShowPip((v) => !v)}
          title={showPip ? 'Hide camera preview' : 'Show camera preview'}
          className="ml-1 p-1.5 rounded-lg text-gray-400 hover:text-gray-600 hover:bg-gray-100 transition-colors focus:outline-none focus:ring-2 focus:ring-gray-300"
          aria-label={showPip ? 'Hide camera preview' : 'Show camera preview'}
          aria-pressed={showPip}
        >
          {/* Camera icon */}
          <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 24 24"
            fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M23 7l-7 5 7 5V7z"/>
            <rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
          </svg>
        </button>
      </div>

      {/* ── Deviation buffer progress ─────────────────────────────────────── */}
      {showBuffer && (
        <div className="px-1 space-y-1" aria-label="Deviation buffer progress">
          <div className="flex justify-between text-[10px] font-mono text-gray-400">
            <span>Deviation buffer</span>
            <span>
              {Math.min(deviationMs, bufferDurationMs).toLocaleString()} /{' '}
              {bufferDurationMs.toLocaleString()} ms
            </span>
          </div>
          <div
            className="h-1.5 w-full bg-gray-100 rounded-full overflow-hidden"
            role="progressbar"
            aria-valuenow={Math.round(bufferPct)}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              className={`h-full rounded-full transition-all duration-100 ${
                status === STATUS.FLAGGED ? 'bg-red-500' : 'bg-amber-400'
              }`}
              style={{ width: `${bufferPct}%` }}
            />
          </div>
        </div>
      )}

      {/* ── Camera / permission error ─────────────────────────────────────── */}
      {cameraError && (
        <div
          className="flex items-start gap-3 px-4 py-3 bg-red-50 border border-red-200 rounded-xl text-sm text-red-700"
          role="alert"
        >
          {/* Warning icon */}
          <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 shrink-0 mt-0.5"
            viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
            strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
          </svg>
          <p>{cameraError}</p>
        </div>
      )}

      {/* ── PiP webcam preview ────────────────────────────────────────────── */}
      {showPip && !cameraError && (
        <div
          className={`
            relative overflow-hidden rounded-xl border border-gray-200 bg-black shadow-md
            transition-all duration-300 ease-in-out
            ${pipMinimized ? 'h-8' : 'aspect-video'}
          `}
        >
          {/* Mirrored live video — syncs srcObject from hidden element */}
          {!pipMinimized && <PipMirror sourceRef={videoRef} />}

          {/* Status overlay (when expanded) */}
          {!pipMinimized && (
            <div className="absolute inset-x-0 bottom-0 px-2 py-1.5 bg-gradient-to-t from-black/70 to-transparent">
              <span className="flex items-center gap-1.5 text-[10px] text-white font-medium">
                <span
                  className={`w-2 h-2 rounded-full ${
                    ui.dot.replace('animate-pulse', '').trim()
                  }`}
                />
                {ui.label}
              </span>
            </div>
          )}

          {/* Minimised label */}
          {pipMinimized && (
            <span className="absolute left-3 inset-y-0 flex items-center text-[10px] text-gray-400 font-mono">
              Camera preview
            </span>
          )}

          {/* Expand / minimise toggle */}
          <button
            onClick={() => setPipMinimized((v) => !v)}
            className="absolute top-1.5 right-1.5 p-0.5 rounded bg-black/40 text-white hover:bg-black/60 transition focus:outline-none focus:ring-1 focus:ring-white/60"
            aria-label={pipMinimized ? 'Expand preview' : 'Minimise preview'}
          >
            <svg xmlns="http://www.w3.org/2000/svg" className="h-3 w-3" viewBox="0 0 24 24"
              fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
              {pipMinimized
                ? <>
                    <polyline points="15 3 21 3 21 9"/>
                    <polyline points="9 21 3 21 3 15"/>
                    <line x1="21" y1="3" x2="14" y2="10"/>
                    <line x1="3" y1="21" x2="10" y2="14"/>
                  </>
                : <>
                    <polyline points="4 14 10 14 10 20"/>
                    <polyline points="20 10 14 10 14 4"/>
                    <line x1="10" y1="14" x2="3" y2="21"/>
                    <line x1="21" y1="3" x2="14" y2="10"/>
                  </>
              }
            </svg>
          </button>
        </div>
      )}
    </div>
  );
}


// ─── PipMirror ────────────────────────────────────────────────────────────────
/**
 * Renders a <video> that mirrors the hidden MediaPipe source video.
 * Uses a polling interval to copy the srcObject reference once the stream starts,
 * avoiding any dependency on the underlying camera internals.
 */
function PipMirror({ sourceRef }) {
  const mirrorRef = useRef(null);

  useEffect(() => {
    const trySync = () => {
      const src    = sourceRef.current;
      const mirror = mirrorRef.current;
      if (!src || !mirror) return;
      if (src.srcObject && mirror.srcObject !== src.srcObject) {
        mirror.srcObject = src.srcObject;
        mirror.play().catch(() => { /* user gesture may be needed */ });
      }
    };

    // Poll briefly until the stream attaches, then slow down
    const fast  = setInterval(trySync, 100);
    const slow  = setTimeout(() => {
      clearInterval(fast);
      setInterval(trySync, 1000); // keep syncing in case stream restarts
    }, 3000);

    return () => {
      clearInterval(fast);
      clearTimeout(slow);
    };
  }, [sourceRef]);

  return (
    <video
      ref={mirrorRef}
      autoPlay
      playsInline
      muted
      /* Mirror the image so the user sees a natural reflection */
      className="w-full h-full object-cover"
      style={{ transform: 'scaleX(-1)' }}
      aria-label="Camera preview"
    />
  );
}
