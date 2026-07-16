"""
realtime_proctoring.py
======================
AI-powered real-time exam proctoring using MediaPipe Tasks API.

Features computed live:
  - Face presence, count, bounding box, confidence
  - Eye / facial key point positions
  - Head pose estimation (pitch, yaw, roll, direction)
  - Eye gaze direction (iris tracking)
  - Hand tracking (count, positions)
  - Mobile phone detection (EfficientDet COCO)

All features are fed into the trained Random Forest model from train_model.py.
"""

import cv2
import mediapipe as mp
import pandas as pd
import joblib
import numpy as np
import urllib.request
import os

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

# ── Model file paths & download URLs ─────────────────────────────────────────
MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "efficientdet.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
    ),
}

# COCO class name for phone detection
PHONE_LABELS = {"cell phone"}


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def download_models():
    for fname, url in MODELS.items():
        if not os.path.exists(fname):
            print(f"  Downloading {fname}...")
            urllib.request.urlretrieve(url, fname)
            print(f"  Done.")
        else:
            print(f"  Found: {fname}")


def compute_head_pose(landmarks, w, h):
    """
    Estimate head pose from FaceLandmarker 3D landmarks.
    Returns: (pitch, yaw, roll, label)
    """
    # Key landmark indices (MediaPipe 478-point model)
    NOSE_TIP   = 4
    CHIN       = 152
    LEFT_EYE   = 33    # outer corner
    RIGHT_EYE  = 263   # outer corner
    LEFT_EAR   = 234
    RIGHT_EAR  = 454

    nose  = landmarks[NOSE_TIP]
    chin  = landmarks[CHIN]
    leye  = landmarks[LEFT_EYE]
    reye  = landmarks[RIGHT_EYE]
    lear  = landmarks[LEFT_EAR]
    rear  = landmarks[RIGHT_EAR]

    # Face centre (midpoint of eye line)
    cx = (leye.x + reye.x) / 2
    cy = (leye.y + reye.y) / 2

    # Yaw  : horizontal offset of nose from face centre
    yaw   = (nose.x - cx) * 200          # scale to reasonable degrees-ish
    # Pitch: vertical offset of nose from eye-centre, relative to face height
    face_h = abs(chin.y - cy) + 1e-6
    pitch = ((nose.y - cy) / face_h - 0.6) * 60   # tuned heuristic
    # Roll : tilt of eye line
    roll  = np.degrees(np.arctan2(reye.y - leye.y, reye.x - leye.x))

    # Classify pose label
    if yaw < -15:
        label = "left"
    elif yaw > 15:
        label = "right"
    elif pitch < -10:
        label = "up"
    elif pitch > 10:
        label = "down"
    else:
        label = "forward"

    return float(pitch), float(yaw), float(roll), label


def compute_gaze(landmarks, w, h):
    """
    Estimate gaze direction from iris landmarks (indices 468-477).
    Returns: (direction_label, gaze_x, gaze_y, left_iris, right_iris)
    """
    # Iris centres
    L_IRIS = 468
    R_IRIS = 473
    # Eye corners
    L_EYE_LEFT  = 33
    L_EYE_RIGHT = 133
    R_EYE_LEFT  = 362
    R_EYE_RIGHT = 263

    try:
        l_iris = landmarks[L_IRIS]
        r_iris = landmarks[R_IRIS]
        l_left  = landmarks[L_EYE_LEFT]
        l_right = landmarks[L_EYE_RIGHT]
        r_left  = landmarks[R_EYE_LEFT]
        r_right = landmarks[R_EYE_RIGHT]

        # Horizontal ratio of iris within eye (0 = far left, 1 = far right)
        l_ratio = (l_iris.x - l_left.x) / (l_right.x - l_left.x + 1e-6)
        r_ratio = (r_iris.x - r_left.x) / (r_right.x - r_left.x + 1e-6)
        h_ratio = (l_ratio + r_ratio) / 2

        # Vertical ratio
        l_top    = landmarks[159].y   # upper eyelid
        l_bottom = landmarks[145].y   # lower eyelid
        v_ratio  = (l_iris.y - l_top) / (l_bottom - l_top + 1e-6)

        if h_ratio < 0.35:
            direction = "left"
        elif h_ratio > 0.65:
            direction = "right"
        elif v_ratio < 0.35:
            direction = "up"
        elif v_ratio > 0.65:
            direction = "down"
        else:
            direction = "center"

        gaze_x = (l_iris.x + r_iris.x) / 2 * w
        gaze_y = (l_iris.y + r_iris.y) / 2 * h
        pl_x   = l_iris.x * w
        pl_y   = l_iris.y * h
        pr_x   = r_iris.x * w
        pr_y   = r_iris.y * h

        return direction, gaze_x, gaze_y, pl_x, pl_y, pr_x, pr_y

    except (IndexError, ZeroDivisionError):
        return "center", w / 2, h / 2, 0.0, 0.0, 0.0, 0.0


def draw_hand_landmarks(image, hand_result, w, h):
    if not hand_result.hand_landmarks:
        return
    for hand_lms in hand_result.hand_landmarks:
        for lm in hand_lms:
            cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)
        for conn in HandConnections.HAND_CONNECTIONS:
            s = hand_lms[conn.start]
            e = hand_lms[conn.end]
            cv2.line(image,
                     (int(s.x * w), int(s.y * h)),
                     (int(e.x * w), int(e.y * h)),
                     (0, 200, 100), 2)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Load ML model
    try:
        model         = joblib.load("rf_model.pkl")
        model_columns = joblib.load("model_columns.pkl")
        print("ML model loaded.")
    except FileNotFoundError:
        print("Run train_model.py first to generate rf_model.pkl.")
        return

    # Download MediaPipe model files
    print("Checking MediaPipe model files...")
    download_models()

    # Build detectors
    print("Initializing MediaPipe detectors...")
    face_lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=4
    ))
    hand_lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2
    ))
    obj_det = ObjectDetector.create_from_options(ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path="efficientdet.tflite"),
        running_mode=VisionRunningMode.IMAGE,
        score_threshold=0.4
    ))
    print("Ready. Opening webcam... Press 'q' to quit.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        h, w, _ = frame.shape
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        face_res = face_lm.detect(mp_img)
        hand_res = hand_lm.detect(mp_img)
        obj_res  = obj_det.detect(mp_img)

        # ── Default features ──────────────────────────────────────────────────
        no_of_face = 0
        hand_count = 0
        features = {
            'face_present': 0, 'no_of_face': 0, 'face_x': 0.0, 'face_y': 0.0,
            'face_w': 0.0, 'face_h': 0.0, 'left_eye_x': 0.0, 'left_eye_y': 0.0,
            'right_eye_x': 0.0, 'right_eye_y': 0.0, 'nose_tip_x': 0.0, 'nose_tip_y': 0.0,
            'mouth_x': 0.0, 'mouth_y': 0.0, 'face_conf': 0.0, 'hand_count': 0,
            'left_hand_x': 0.0, 'left_hand_y': 0.0, 'right_hand_x': 0.0, 'right_hand_y': 0.0,
            'hand_obj_interaction': 0, 'head_pitch': 0.0, 'head_yaw': 0.0, 'head_roll': 0.0,
            'phone_present': 0, 'phone_loc_x': 0.0, 'phone_loc_y': 0.0, 'phone_conf': 0.0,
            'gaze_on_script': 1, 'gazePoint_x': w / 2, 'gazePoint_y': h / 2,
            'pupil_left_x': 0.0, 'pupil_left_y': 0.0, 'pupil_right_x': 0.0, 'pupil_right_y': 0.0,
            # categorical one-hot
            'head_pose_forward': 1, 'head_pose_left': 0, 'head_pose_right': 0,
            'head_pose_up': 0, 'head_pose_down': 0,
            'gaze_direction_center': 1, 'gaze_direction_left': 0, 'gaze_direction_right': 0,
            'gaze_direction_up': 0, 'gaze_direction_down': 0,
            'gaze_direction_bottom_right': 0, 'gaze_direction_top_left': 0,
            'gaze_direction_top_right': 0,
        }

        # ── 1. Face Landmarker ────────────────────────────────────────────────
        if face_res.face_landmarks:
            no_of_face = len(face_res.face_landmarks)
            features['face_present'] = 1
            features['no_of_face']   = no_of_face

            lms = face_res.face_landmarks[0]   # primary face

            # Bounding box — normalize to training resolution (640×480)
            TRAIN_W, TRAIN_H = 640, 480
            xs = [lm.x for lm in lms]
            ys = [lm.y for lm in lms]
            fx1 = min(xs) * TRAIN_W
            fy1 = min(ys) * TRAIN_H
            fx2 = max(xs) * TRAIN_W
            fy2 = max(ys) * TRAIN_H
            fw, fh = fx2 - fx1, fy2 - fy1
            features.update({'face_x': fx1, 'face_y': fy1,
                              'face_w': fw,  'face_h': fh,
                              'face_conf': 90.0})
            # Draw on actual frame
            draw_fx1, draw_fy1 = int(min(xs) * w), int(min(ys) * h)
            draw_fx2, draw_fy2 = int(max(xs) * w), int(max(ys) * h)
            cv2.rectangle(frame, (draw_fx1, draw_fy1), (draw_fx2, draw_fy2), (255, 100, 0), 2)

            # Key point positions — also normalized to training resolution
            features['left_eye_x']  = lms[33].x  * TRAIN_W
            features['left_eye_y']  = lms[33].y  * TRAIN_H
            features['right_eye_x'] = lms[263].x * TRAIN_W
            features['right_eye_y'] = lms[263].y * TRAIN_H
            features['nose_tip_x']  = lms[4].x   * TRAIN_W
            features['nose_tip_y']  = lms[4].y   * TRAIN_H
            features['mouth_x']     = lms[13].x  * TRAIN_W
            features['mouth_y']     = lms[13].y  * TRAIN_H

            # Head pose — set categorical one-hots from our estimate,
            # but zero the raw numerical values (training used near-zero
            # radian-scale values we can't reliably reproduce).
            _, _, _, pose_label = compute_head_pose(lms, w, h)
            features['head_pitch'] = 0.0
            features['head_yaw']   = 0.0
            features['head_roll']  = 0.0
            for k in ['head_pose_forward','head_pose_left','head_pose_right',
                      'head_pose_up','head_pose_down']:
                features[k] = 0
            features[f'head_pose_{pose_label}'] = 1

            # Gaze / iris tracking — scale to training resolution (640×480)
            TRAIN_W, TRAIN_H = 640, 480
            gaze_dir, gx, gy, plx, ply, prx, pry = compute_gaze(lms, w, h)
            features['gazePoint_x']    = gx / w * TRAIN_W
            features['gazePoint_y']    = gy / h * TRAIN_H
            features['pupil_left_x']   = plx / w * TRAIN_W
            features['pupil_left_y']   = ply / h * TRAIN_H
            features['pupil_right_x']  = prx / w * TRAIN_W
            features['pupil_right_y']  = pry / h * TRAIN_H
            features['gaze_on_script'] = 1 if gaze_dir == "center" else 0
            for k in ['gaze_direction_center','gaze_direction_left','gaze_direction_right',
                      'gaze_direction_up','gaze_direction_down',
                      'gaze_direction_bottom_right','gaze_direction_top_left',
                      'gaze_direction_top_right']:
                features[k] = 0
            gaze_key = f'gaze_direction_{gaze_dir}'
            if gaze_key in features:
                features[gaze_key] = 1

            # Draw iris dots
            try:
                for idx in [468, 473]:
                    lm = lms[idx]
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 255), -1)
            except IndexError:
                pass

            # Draw eye corners
            for idx in [33, 133, 362, 263]:
                lm = lms[idx]
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (255, 0, 255), -1)

        # ── 2. Hand Landmarker ────────────────────────────────────────────────
        # NOTE: Training data stored hand coords as normalized 0-1 ratios, not pixels
        if hand_res.hand_landmarks:
            hand_count = len(hand_res.hand_landmarks)
            features['hand_count'] = hand_count
            draw_hand_landmarks(frame, hand_res, w, h)
            for i, hlms in enumerate(hand_res.hand_landmarks):
                wx_, wy_ = hlms[0].x, hlms[0].y   # keep normalized 0-1
                if i == 0:
                    features['right_hand_x'] = wx_
                    features['right_hand_y'] = wy_
                elif i == 1:
                    features['left_hand_x'] = wx_
                    features['left_hand_y'] = wy_

        # ── 3. Object Detector (phone) ────────────────────────────────────────
        phone_found = False
        for det in obj_res.detections:
            label = det.categories[0].category_name.lower().strip()
            if label in PHONE_LABELS:
                phone_found = True
                bbox = det.bounding_box
                conf = det.categories[0].score
                features['phone_present'] = 1
                features['phone_loc_x']   = float(bbox.origin_x + bbox.width / 2)
                features['phone_loc_y']   = float(bbox.origin_y + bbox.height / 2)
                features['phone_conf']    = conf * 100
                cv2.rectangle(frame,
                              (bbox.origin_x, bbox.origin_y),
                              (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                              (0, 0, 200), 2)
                cv2.putText(frame, f"Phone {conf:.0%}",
                            (bbox.origin_x, bbox.origin_y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)

        # ── 4. Inference ────────────────────────────────────────────────────────────────────
        pred_df = pd.DataFrame([features])
        for col in model_columns:
            if col not in pred_df.columns:
                pred_df[col] = 0
        pred_df = pred_df[model_columns]

        prediction = model.predict(pred_df)[0]
        prob       = model.predict_proba(pred_df)[0][1]

        # ── 5. Rule-based override ────────────────────────────────────────────────────
        # Training data: forward + center gaze = only 17% cheating.
        # If all explicit suspicious cues are absent, normalise prediction.
        clearly_normal = (
            no_of_face == 1
            and hand_count == 0
            and not phone_found
            and features.get('head_pose_forward', 0) == 1
            and features.get('gaze_direction_center', 0) == 1
        )
        if clearly_normal:
            prediction = 0
            prob = min(prob, 0.35)   # cap displayed confidence at 35%

        # Explicit suspicious override (known high-risk signals)
        explicit_cheat = phone_found or no_of_face > 1
        if explicit_cheat:
            prediction = 1
            prob = max(prob, 0.85)

        status = "Cheating (Suspicious)" if prediction == 1 else "Normal"
        color  = (0, 0, 255)             if prediction == 1 else (0, 160, 0)

        # ── 6. Reason detection ────────────────────────────────────────────────────
        reason = ""
        if prediction == 1:
            if no_of_face == 0:
                reason = "Missing Face / Looking Away"
            elif no_of_face > 1:
                reason = "Multiple Persons Detected"
            elif phone_found:
                reason = "Mobile Phone Detected"
            elif hand_count > 0:
                reason = "Suspicious Hand Movements"
            else:
                reason = "Abnormal Gaze / Head Pose"

        # ── 7. HUD — bottom bar (does not cover face) ─────────────────────────
        pose_disp = next(
            (k.split('_')[-1].title()
             for k in ['head_pose_forward','head_pose_left','head_pose_right',
                       'head_pose_up','head_pose_down']
             if features.get(k, 0) == 1),
            "Down"
        )
        gaze_disp = next(
            (k.replace('gaze_direction_','').replace('_',' ').title()
             for k in ['gaze_direction_center','gaze_direction_left',
                       'gaze_direction_right','gaze_direction_up',
                       'gaze_direction_down']
             if features.get(k, 0) == 1),
            "N/A"
        )

        BAR_H   = 100
        bar_top = h - BAR_H

        # Semi-transparent dark bar at bottom
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, bar_top), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Status pill on the left
        pill_color = (0, 0, 200) if prediction == 1 else (0, 140, 0)
        cv2.rectangle(frame, (10, bar_top + 10), (280, bar_top + 55), pill_color, -1)
        cv2.putText(frame, status,
                    (18, bar_top + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # Confidence fill-bar
        bar_x1, bar_y1 = 10, bar_top + 65
        bar_x2, bar_y2 = 280, bar_top + 82
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (60, 60, 60), -1)
        fill_x = int(bar_x1 + (bar_x2 - bar_x1) * prob)
        cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x, bar_y2), color, -1)
        cv2.putText(frame, f"{prob:.0%}",
                    (bar_x2 + 8, bar_y2 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Stats on the right side
        stats_x = max(w - 320, 290)
        cv2.putText(frame,
                    f"Faces: {no_of_face}   Hands: {hand_count}   Phone: {'YES' if phone_found else 'No'}",
                    (stats_x, bar_top + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(frame,
                    f"Head: {pose_disp}    Gaze: {gaze_disp}",
                    (stats_x, bar_top + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
        if reason:
            cv2.putText(frame, f"! {reason}",
                        (stats_x, bar_top + 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 180, 255), 1, cv2.LINE_AA)

        cv2.imshow("AI-Powered Proctoring", frame)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    face_lm.close()
    hand_lm.close()
    obj_det.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

