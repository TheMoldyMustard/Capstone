/**
 * poseMath.js
 * ───────────
 * Pure utility functions for head-pose computation and safe-zone arithmetic.
 *
 * These helpers are intentionally framework-agnostic (no React, no MediaPipe
 * imports) so they can be unit-tested independently and reused in any JS
 * context (Node, browser, or WebWorker).
 *
 * Numerical approach
 * ──────────────────
 * The pitch/yaw formulae deliberately mirror the Python
 * realtime_proctoring.py backend (same 0.55 neutral offset, ×60 / ×200 scale)
 * so that safeZone bounds computed during calibration remain numerically
 * consistent when transferred to the React runtime monitor.
 */

// ─── MediaPipe Face Mesh landmark indices (468-point model) ──────────────────
export const LM = Object.freeze({
  NOSE_TIP:  4,
  CHIN:      152,
  LEFT_EYE:  33,   // outer corner
  RIGHT_EYE: 263,  // outer corner
});

// ═════════════════════════════════════════════════════════════════════════════
// Head-pose estimation
// ═════════════════════════════════════════════════════════════════════════════

/**
 * Compute head pitch, yaw, and roll from a 468-landmark Face Mesh array.
 *
 * All landmark coordinates are normalised (0–1 in x and y).
 * The returned pitch and yaw values use the same scale as the Python backend:
 *   • yaw   ≈ ±20  for a 20° horizontal head turn
 *   • pitch ≈ ±15  for a 15° vertical head tilt
 *
 * @param {Array<{x: number, y: number, z: number}>} lms
 *   Normalised landmark array from MediaPipe FaceMesh.
 * @returns {{ pitch: number, yaw: number, roll: number }}
 */
export function computeHeadPose(lms) {
  const nose  = lms[LM.NOSE_TIP];
  const chin  = lms[LM.CHIN];
  const leye  = lms[LM.LEFT_EYE];
  const reye  = lms[LM.RIGHT_EYE];

  // Horizontal mid-point between the outer eye corners
  const cx    = (leye.x + reye.x) / 2;
  const cy    = (leye.y + reye.y) / 2;

  // Vertical face extent from eye centre-line to chin
  const faceH = Math.abs(chin.y - cy) + 1e-6;   // guard against zero

  // Yaw: nose lateral offset from eye centre-line, scaled to ±degrees
  const yaw   = (nose.x - cx) * 200;

  // Pitch: nose vertical position relative to face height.
  // Neutral offset 0.55 (nose sits ~55% of eye-to-chin below the eye line).
  // Raised from 0.60 → 0.55 to avoid falsely labelling a normal slight
  // upward monitor-viewing angle as "head up".
  const pitch = ((nose.y - cy) / faceH - 0.55) * 60;

  // Roll: clockwise rotation of the inter-eye axis
  const roll  = (Math.atan2(reye.y - leye.y, reye.x - leye.x) * 180) / Math.PI;

  return { pitch, yaw, roll };
}

/**
 * Determine the categorical head-pose direction label.
 *
 * Thresholds (±15° for pitch, ±15° for yaw) are intentionally wider than the
 * hard calibration caps so "forward" remains stable during normal screen use.
 *
 * @param {number} pitch
 * @param {number} yaw
 * @returns {'forward'|'left'|'right'|'up'|'down'}
 */
export function headPoseLabel(pitch, yaw) {
  if (yaw   < -15) return 'left';
  if (yaw   >  15) return 'right';
  if (pitch < -15) return 'up';
  if (pitch >  15) return 'down';
  return 'forward';
}


// ═════════════════════════════════════════════════════════════════════════════
// Safe-zone arithmetic
// ═════════════════════════════════════════════════════════════════════════════

/**
 * Expand a [min, max] interval symmetrically outward from its centre by a
 * fractional margin.
 *
 * Expanding from the centre (rather than multiplying the raw bounds) gives
 * correct behaviour for all-negative, all-positive, and mixed-sign ranges.
 *
 * @example
 *   expandBounds(-5, 10, 1.10)
 *   // centre = 2.5, halfSpan = 7.5 → × 1.10 = 8.25
 *   // → { lo: -5.75, hi: 10.75 }
 *
 * @param {number} min     Lower bound of the calibrated safe zone.
 * @param {number} max     Upper bound of the calibrated safe zone.
 * @param {number} margin  Multiplier (e.g. 1.10 = +10% buffer).
 * @returns {{ lo: number, hi: number }}
 */
export function expandBounds(min, max, margin) {
  const centre   = (min + max) / 2;
  const halfSpan = ((max - min) / 2) * margin;
  return { lo: centre - halfSpan, hi: centre + halfSpan };
}

/**
 * Test whether the given pitch and yaw values fall within the (already
 * expanded) effective safe zone bounds.
 *
 * @param {number} pitch
 * @param {number} yaw
 * @param {{ pitch: { lo: number, hi: number }, yaw: { lo: number, hi: number } }} bounds
 *   Pre-computed expanded bounds (output of `buildEffectiveBounds`).
 * @returns {boolean}
 */
export function isInSafeZone(pitch, yaw, bounds) {
  return (
    pitch >= bounds.pitch.lo &&
    pitch <= bounds.pitch.hi &&
    yaw   >= bounds.yaw.lo   &&
    yaw   <= bounds.yaw.hi
  );
}

/**
 * Convert a raw safeZone calibration object into expanded runtime bounds.
 *
 * @param {{ pitchMin: number, pitchMax: number, yawMin: number, yawMax: number }} safeZone
 * @param {number} [toleranceMargin=1.10]
 * @returns {{ pitch: { lo: number, hi: number }, yaw: { lo: number, hi: number } }}
 */
export function buildEffectiveBounds(safeZone, toleranceMargin = 1.10) {
  return {
    pitch: expandBounds(safeZone.pitchMin, safeZone.pitchMax, toleranceMargin),
    yaw:   expandBounds(safeZone.yawMin,   safeZone.yawMax,   toleranceMargin),
  };
}


// ═════════════════════════════════════════════════════════════════════════════
// Anti-gaming hard caps (mirrors Python CALIB_MAX_ABS_* constants)
// ═════════════════════════════════════════════════════════════════════════════

/** Biomechanical hard cap on calibration pitch readings (degrees). */
export const CALIB_MAX_ABS_PITCH = 18;

/** Biomechanical hard cap on calibration yaw readings (degrees). */
export const CALIB_MAX_ABS_YAW   = 20;

/** Minimum acceptable iris horizontal ratio (0 = far-left socket edge). */
export const CALIB_MIN_IRIS_RATIO = 0.20;

/** Maximum acceptable iris horizontal ratio (1 = far-right socket edge). */
export const CALIB_MAX_IRIS_RATIO = 0.80;

/**
 * Return true if a calibration sample passes all biomechanical hard caps.
 *
 * @param {{ pitch: number, yaw: number, irisRatio: number }} sample
 * @returns {{ valid: boolean, reason: string }}
 */
export function validateCalibSample({ pitch, yaw, irisRatio }) {
  if (Math.abs(pitch) > CALIB_MAX_ABS_PITCH) {
    return { valid: false, reason: `Pitch ${pitch.toFixed(1)}° exceeds ±${CALIB_MAX_ABS_PITCH}°` };
  }
  if (Math.abs(yaw) > CALIB_MAX_ABS_YAW) {
    return { valid: false, reason: `Yaw ${yaw.toFixed(1)}° exceeds ±${CALIB_MAX_ABS_YAW}°` };
  }
  if (irisRatio < CALIB_MIN_IRIS_RATIO || irisRatio > CALIB_MAX_IRIS_RATIO) {
    return { valid: false, reason: `Iris ratio ${irisRatio.toFixed(2)} outside [${CALIB_MIN_IRIS_RATIO}, ${CALIB_MAX_IRIS_RATIO}]` };
  }
  return { valid: true, reason: '' };
}
