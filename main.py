"""
main.py

Secure Virtual Mouse with

1. CNN Hand Spoof Detection
2. Replay Attack Detection
3. Decision Engine
4. Gesture Control

"""

import cv2
import mediapipe as mp
import numpy as np

from modules.cnn_detector import CNNDetector
from modules.replay_detector import ReplayDetector
from modules.decision_engine import DecisionEngine
from modules.gesture_control import GestureController
from face_auth.sface_detector import FaceDetector

# ==========================================
# INITIALIZE MODULES
# ==========================================

cnn_detector = CNNDetector()

replay_detector = ReplayDetector()

decision_engine = DecisionEngine()

gesture_controller = GestureController()
face_detector = FaceDetector()

face_verified = False
verified_name = ""
verified_role = ""

stable_count = 0
REQUIRED_FACE_FRAMES = 10

print("===================================")
print("All Modules Loaded Successfully")
print("===================================")

# ==========================================
# MEDIAPIPE HANDS
# ==========================================

mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot Open Camera")

    exit()

print("Camera Started Successfully")

# ==========================================
# WINDOW SETTINGS
# ==========================================

WINDOW_NAME = "Secure Virtual Mouse"

cv2.namedWindow(WINDOW_NAME)

IMG_SIZE = 128

print("System Ready...")
# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ==============================
    # FACE RECOGNITION
    # ==============================

    name, role, score, bbox = face_detector.recognize(frame)
    face_missing_count = 0
    MAX_FACE_MISSING = 15   # About half a second at 30 FPS
    # Session security
    if face_verified:
        if name == verified_name:
            face_missing_count = 0
        else:
            face_missing_count += 1
            if face_missing_count >= MAX_FACE_MISSING:
                print("Session Ended")

                face_verified = False
                verified_name = ""
                verified_role = ""
                stable_count = 0

                gesture_controller.clear_buffer()

                continue

    if bbox is not None:
        x, y, w, h = bbox
        color = (0,255,0) if name != "Unknown" else (0,0,255)
        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            name,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
         )
    if name != "Unknown":
        stable_count += 1
        if stable_count >= REQUIRED_FACE_FRAMES:
            face_verified = True
            verified_name = name
            verified_role = role
    else:
        stable_count = 0

    # ==============================
    # FACE NOT VERIFIED
    # ==============================

    if not face_verified:

        cv2.putText(
            frame,
            "Please Verify Face",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,0,255),
            2
        )

        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        continue

    # ==============================
    # FACE VERIFIED
    # ==============================

    cv2.putText(
        frame,
        f"Welcome {verified_role}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        verified_name,
        (20,75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )
    cv2.putText(
        frame,
        "Face Verified",
        (20,110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    # ==============================
    # HAND DETECTION STARTS HERE
    # ==============================

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    h, w, _ = frame.shape

    hand_crop = None

    xmin = ymin = xmax = ymax = 0


    # ======================================
    # HAND DETECTION
    # ======================================

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        x_list = []
        y_list = []

        for lm in hand_landmarks.landmark:

            x = int(lm.x * w)
            y = int(lm.y * h)

            x_list.append(x)
            y_list.append(y)

        xmin = max(min(x_list) - 20, 0)
        ymin = max(min(y_list) - 20, 0)

        xmax = min(max(x_list) + 20, w)
        ymax = min(max(y_list) + 20, h)

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        hand_crop = frame[
            ymin:ymax,
            xmin:xmax
        ]

        # ==========================================
        # CNN HAND SPOOF DETECTION
        # ==========================================

        if hand_crop is None or hand_crop.size == 0:
            continue

        predicted_class, confidence = cnn_detector.predict(hand_crop)

        # ==========================================
        # REPLAY DETECTION
        # ==========================================

        replay_score = replay_detector.detect(frame)

        # ==========================================
        # FINAL DECISION
        # ==========================================

        result = decision_engine.decide(
            predicted_class,
            replay_score
        )

        status = result["status"]
        reason = result["reason"]

        # ==========================================
        # DISPLAY STATUS
        # ==========================================

        if status == "REAL":

            box_color = (0, 255, 0)

        else:

            box_color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            box_color,
            3
        )

        cv2.putText(
            frame,
            f"{status} ({confidence*100:.2f}%)",
            (xmin, ymin - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            box_color,
            2
        )

        cv2.putText(
            frame,
            reason,
            (xmin, ymin - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )
                # ==========================================
        # GESTURE CONTROL
        # Only execute if authenticated as REAL
        # ==========================================

        if status == "REAL":

            # Classify current hand gesture
            raw_gesture, gesture_confidence, ix, iy = (
                gesture_controller.classify_raw(
                    frame,
                    hand_landmarks.landmark
                )
            )

            # Stabilize gesture over multiple frames
            stable_gesture = (
                gesture_controller.update_stable_gesture(
                    raw_gesture
                )
            )

            # Execute mouse action
            action = gesture_controller.execute(
                stable_gesture,
                ix,
                iy,
                frame
            )

            # Show gesture information
            cv2.putText(
                frame,
                f"Gesture : {raw_gesture}",
                (20,140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )
            cv2.putText(
                frame,
                f"Action : {action}",
                (20,175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

        else:

            # Prevent accidental execution
            gesture_controller.clear_buffer()

            cv2.putText(
                frame,
                "VIRTUAL MOUSE BLOCKED",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )

            cv2.putText(
                frame,
                "Spoof Attack Detected",
                (20,75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )
                # ==========================================
    # NO HAND DETECTED
    # ==========================================

    else:

        gesture_controller.clear_buffer()

        cv2.putText(
            frame,
            "No Hand Detected",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,0,255),
            2
        )

    # ==========================================
    # PRESS Q TO EXIT
    # ==========================================

    cv2.putText(
        frame,
        "Press Q to Exit",
        (20, frame.shape[0]-20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,0),
        2
    )

    # ==========================================
    # SHOW MAIN WINDOW
    # ==========================================

    cv2.imshow(
        WINDOW_NAME,
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        print("Exiting Secure Virtual Mouse...")
        break

# ==========================================
# RELEASE RESOURCES
# ==========================================

cap.release()

hands.close()

cv2.destroyAllWindows()

print("===================================")
print("Application Closed Successfully")
print("===================================")