"""
engine.py

Secure Touchless Virtual Mouse Engine

Pipeline:

Camera
   ↓
Face Verification
   ↓
Hand Detection
   ↓
CNN Hand Spoof Detection
   ↓
Replay / Phone Detection
   ↓
Binary Decision Engine
   ↓
0 = REAL
1 = SPOOF
   ↓
REAL  → Gesture Control / Mouse Enabled
SPOOF → Mouse Blocked
"""

import time
from collections import deque

import cv2
import mediapipe as mp

from modules.cnn_detector import CNNDetector
from modules.feature_detector import FeatureDetector
from modules.replay_detector import ReplayDetector
from modules.screen_guard import ScreenGuard
from modules.body_guard import BodyGuard
from modules.decision_engine import DecisionEngine
from modules.gesture_control import GestureController
from face_auth.sface_detector import FaceDetector
from config import (
    HAND_CROP_MARGIN, CNN_SMOOTH_FRAMES,
    CNN_SPOOF_THRESHOLD, CNN_INSTANT_BLOCK,
    SPOOF_BACKEND, FEATURE_MODEL_PATH,
    SCREEN_GUARD_ENABLED, BODY_GUARD_ENABLED,
    MIN_FACE_WIDTH_RATIO, SMALL_FACE_BLOCKS,
)


def put_text_fit(img, text, org, scale, color, thickness=2):
    """cv2.putText that keeps the whole text inside the frame (shrinks / shifts it if needed)."""

    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = img.shape[:2]

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    while tw > w - 10 and scale > 0.3:
        scale -= 0.05
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    x = int(min(max(org[0], 5), max(5, w - tw - 5)))
    y = int(min(max(org[1], th + 5), h - 5))

    cv2.putText(img, text, (x, y), font, scale, color, thickness)


HUD_BG = (48, 36, 28)          # dark navy (BGR)
HUD_OK = (120, 220, 120)
HUD_BAD = (90, 90, 245)
HUD_WARN = (80, 190, 250)
HUD_TEXT = (235, 235, 235)


def draw_status_bar(img, left="", left_color=HUD_TEXT, right="", right_color=HUD_TEXT):
    """One slim status bar across the top of the video (replaces the many large text lines)."""

    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = img.shape[:2]
    bar_h = 32

    cv2.rectangle(img, (0, 0), (w, bar_h), HUD_BG, -1)

    if left:
        put_text_fit(img, left, (12, 22), 0.55, left_color, 1)

    if right:
        scale = 0.55
        (tw, _), _ = cv2.getTextSize(right, font, scale, 1)
        put_text_fit(img, right, (w - tw - 12, 22), scale, right_color, 1)


# ==========================================================
# CONFIGURATION
# ==========================================================

REQUIRED_FACE_FRAMES = 10

MAX_FACE_MISSING = 15


class SecureMouseEngine:

    # ======================================================
    # INITIALIZATION
    # ======================================================

    @staticmethod
    def _load_spoof_detector():
        """Feature-based detector if available, otherwise the CNN (same interface)."""

        if SPOOF_BACKEND == "features":

            try:

                return FeatureDetector(FEATURE_MODEL_PATH)

            except Exception as e:

                print(f"!! feature model not usable ({e}); falling back to the CNN")

        return CNNDetector()

    def __init__(self):

        self.ready = False
        self.init_error = None

        # --------------------------------------------------
        # INITIALIZE ALL MODULES
        # --------------------------------------------------

        try:

            self.cnn_detector = self._load_spoof_detector()

            self.replay_detector = ReplayDetector()

            self.decision_engine = DecisionEngine()

            self.gesture_controller = GestureController()

            self.face_detector = FaceDetector()

            # --------------------------------------------------
            # MEDIAPIPE HANDS
            # --------------------------------------------------

            self.mp_hands = mp.solutions.hands

            self.mp_draw = mp.solutions.drawing_utils

            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7
            )

            # screen guard (face/hand shown on a phone or monitor) and body guard (hand belongs to the verified person)
            self.screen_guard = ScreenGuard()

            self.body_guard = BodyGuard(mp)

            self.ready = True

            print("===================================")
            print(" SecureMouseEngine READY")
            print("===================================")

        except Exception as exc:

            self.init_error = str(exc)

            print("===================================")
            print(" ENGINE INITIALIZATION ERROR")
            print("===================================")
            print(self.init_error)

        # ==================================================
        # FACE SESSION STATE
        # ==================================================

        self.face_verified = False

        self.verified_name = ""

        self.verified_role = ""

        self.stable_count = 0

        # ==================================================
        # FACE MISSING DEBOUNCE
        # ==================================================

        self.face_missing_count = 0

        self.MAX_FACE_MISSING = MAX_FACE_MISSING

        # ==================================================
        # EVENT / ACCESS LOG
        # ==================================================

        self.events = deque(maxlen=50)

        self.access_log = deque(maxlen=200)

        # ==================================================
        # LAST STATES
        # ==================================================

        self._last_action = "None"

        self._last_spoof_status = None

        # recent CNN P(spoof) values for temporal smoothing
        self.cnn_history = deque(maxlen=CNN_SMOOTH_FRAMES)

    # ======================================================
    # EVENT LOG
    # ======================================================

    def log(self, message, level="info"):

        self.events.appendleft({

            "time": time.strftime("%H:%M:%S"),

            "message": message,

            "level": level

        })

    # ======================================================
    # ACCESS LOG
    # ======================================================

    def record_event(
        self,
        name,
        role,
        face_status,
        hand_status,
        replay_status,
        decision
    ):

        now = time.localtime()

        self.access_log.appendleft({

            "date": time.strftime(
                "%Y-%m-%d",
                now
            ),

            "time": time.strftime(
                "%H:%M:%S",
                now
            ),

            "name": name or "—",

            "role": role or "—",

            "face_status": face_status,

            "hand_status": hand_status,

            "replay_status": replay_status,

            "decision": decision

        })

    # ======================================================
    # RESET SESSION
    # ======================================================

    def reset_session(self):

        self.face_verified = False

        self.verified_name = ""

        self.verified_role = ""

        self.stable_count = 0

        self.face_missing_count = 0

        self._last_spoof_status = None

        self._last_action = "None"

        self.cnn_history.clear()

        # --------------------------------------------------
        # RESET GESTURE CONTROLLER
        # --------------------------------------------------

        try:

            self.gesture_controller.clear_buffer()

        except Exception:
            pass

        # --------------------------------------------------
        # RESET DECISION ENGINE
        # --------------------------------------------------

        try:

            self.decision_engine.reset()

        except Exception:
            pass

        # --------------------------------------------------
        # RESET REPLAY DETECTOR
        # --------------------------------------------------

        try:

            self.replay_detector.reset()

        except Exception:
            pass

        # --------------------------------------------------
        # RESET SCREEN / BODY GUARDS
        # --------------------------------------------------

        for guard in (getattr(self, "screen_guard", None), getattr(self, "body_guard", None)):

            try:

                if guard is not None:
                    guard.reset()

            except Exception:
                pass

    # ======================================================
    # PROCESS ONE CAMERA FRAME
    # ======================================================

    def process_frame(self, frame):

        """
        Input:
            BGR camera frame

        Output:
            annotated_frame
            status dictionary
        """

        # ==================================================
        # KEEP ORIGINAL CLEAN FRAME
        # ==================================================

        analysis_frame = frame.copy()

        # ==================================================
        # STATUS
        # ==================================================

        status = {

            "face_verified": False,

            "verified_name": "",

            "verified_role": "",

            "face_similarity_score": None,

            "hand_detected": False,

            "spoof_status": None,

            "spoof_reason": "",

            "spoof_confidence": 0.0,

            "replay_score": 0,

            "phone_detected": False,

            "binary_prediction": None,

            "gesture_raw": "None",

            "gesture_stable": "None",

            "action": "None",

            "blocked": False,

            "session_ended": False,

            "face_ratio": None,

            "guard_reason": "",

            "body_verdict": ""

        }

        # ==================================================
        # ENGINE CHECK
        # ==================================================

        if not self.ready:

            draw_status_bar(frame, "Engine not ready", HUD_BAD)

            return frame, status

        # ==================================================
        # FACE RECOGNITION
        # YuNet + SFace
        # ==================================================

        name, role, score, bbox = (
            self.face_detector.recognize(
                analysis_frame
            )
        )

        # --------------------------------------------------
        # FACE SIMILARITY SCORE
        # --------------------------------------------------

        if score is not None:

            status["face_similarity_score"] = round(
                float(score),
                3
            )

        else:

            status["face_similarity_score"] = 0.0

        # ==================================================
        # FACE SESSION SECURITY
        # ==================================================

        session_ended = False

        if self.face_verified:

            if name == self.verified_name:

                self.face_missing_count = 0

            else:

                self.face_missing_count += 1

                if (
                    self.face_missing_count
                    >= self.MAX_FACE_MISSING
                ):

                    self.log(
                        f"Session ended: "
                        f"{self.verified_name} "
                        f"no longer verified",
                        "warn"
                    )

                    self.record_event(
                        self.verified_name,
                        self.verified_role,
                        "Unknown",
                        "—",
                        "—",
                        "Session Ended"
                    )

                    self.face_verified = False

                    self.verified_name = ""

                    self.verified_role = ""

                    self.stable_count = 0

                    self.face_missing_count = 0

                    self.cnn_history.clear()

                    try:
                        self.gesture_controller.clear_buffer()
                    except Exception:
                        pass

                    session_ended = True

        # ==================================================
        # DRAW FACE BOX
        # ==================================================

        if bbox is not None:

            fx, fy, fbw, fbh = bbox

            if name != "Unknown":

                face_color = (
                    0,
                    255,
                    0
                )

            else:

                face_color = (
                    0,
                    0,
                    255
                )

            cv2.rectangle(
                frame,
                (fx, fy),
                (fx + fbw, fy + fbh),
                face_color,
                2
            )

            put_text_fit(frame, name, (fx, max(fy - 8, 46)), 0.55, face_color, 1)

            status["face_ratio"] = round(fbw / float(frame.shape[1]), 3)
            status["face_min"] = MIN_FACE_WIDTH_RATIO

        # ==================================================
        # FACE VERIFICATION
        # ==================================================

        # a face that is much smaller than a real face in front of the camera (for example a face shown on a
        # phone or monitor) cannot start a session
        face_too_small = bool(
            SCREEN_GUARD_ENABLED
            and SMALL_FACE_BLOCKS
            and status["face_ratio"] is not None
            and status["face_ratio"] < MIN_FACE_WIDTH_RATIO
        )

        if not session_ended:

            if name != "Unknown" and face_too_small:

                self.stable_count = 0

            elif name != "Unknown":

                self.stable_count += 1

                if (
                    self.stable_count
                    >= REQUIRED_FACE_FRAMES
                ):

                    if not self.face_verified:

                        self.log(
                            f"Face verified: "
                            f"{name} ({role})",
                            "success"
                        )

                        self.record_event(
                            name,
                            role,
                            "Verified",
                            "—",
                            "—",
                            "Access Granted"
                        )

                    self.face_verified = True

                    self.verified_name = name

                    self.verified_role = role

            else:

                self.stable_count = 0

        # ==================================================
        # UPDATE FACE STATUS
        # ==================================================

        status["face_verified"] = (
            self.face_verified
        )

        status["verified_name"] = (
            self.verified_name
        )

        status["verified_role"] = (
            self.verified_role
        )

        status["session_ended"] = (
            session_ended
        )

        # ==================================================
        # FACE NOT VERIFIED
        # ==================================================

        if not self.face_verified:

            if session_ended:

                message = "Session Ended"

            else:

                message = "Please Verify Face"

            draw_status_bar(frame, message, HUD_BAD if session_ended else HUD_WARN)

            return frame, status

        # ==================================================
        # DISPLAY FACE VERIFIED
        # ==================================================

        hud_left = f"Verified: {self.verified_name} ({self.verified_role})"
        draw_status_bar(frame, hud_left, HUD_OK)

        pass

        pass

        # ==================================================
        # HAND DETECTION
        # ==================================================

        rgb = cv2.cvtColor(
            analysis_frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(
            rgb
        )

        h, w, _ = frame.shape

        # ==================================================
        # NO HAND
        # ==================================================

        if not results.multi_hand_landmarks:

            self.cnn_history.clear()

            try:
                self.gesture_controller.clear_buffer()
            except Exception:
                pass

            draw_status_bar(frame, hud_left, HUD_OK, "No hand detected", HUD_TEXT)

            return frame, status

        # ==================================================
        # HAND FOUND
        # ==================================================

        status["hand_detected"] = True

        hand_landmarks = (
            results.multi_hand_landmarks[0]
        )

        # ==================================================
        # DRAW HAND LANDMARKS
        # ==================================================

        self.mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS
        )

        # ==================================================
        # HAND BOUNDING BOX
        # ==================================================

        x_list = []

        y_list = []

        for lm in hand_landmarks.landmark:

            x_list.append(
                int(lm.x * w)
            )

            y_list.append(
                int(lm.y * h)
            )

        xmin = max(
            min(x_list) - HAND_CROP_MARGIN,
            0
        )

        ymin = max(
            min(y_list) - HAND_CROP_MARGIN,
            0
        )

        xmax = min(
            max(x_list) + HAND_CROP_MARGIN,
            w
        )

        ymax = min(
            max(y_list) + HAND_CROP_MARGIN,
            h
        )

        # ==================================================
        # TEMPORARY HAND BOX
        # ==================================================

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        # ==================================================
        # CLEAN HAND CROP
        # ==================================================

        hand_crop = analysis_frame[
            ymin:ymax,
            xmin:xmax
        ]

        if (
            hand_crop is None
            or hand_crop.size == 0
        ):

            return frame, status

        # ==================================================
        # CNN HAND SPOOF DETECTION
        # ==================================================

        p_spoof = self.cnn_detector.predict_spoof_prob(
            hand_crop
        )

        if p_spoof is None:

            p_spoof = 0.0

        # Temporal smoothing: average P(spoof) over the last few frames so a
        # single wrong frame cannot flip the decision. A single very confident
        # spoof frame still blocks immediately.
        self.cnn_history.append(p_spoof)

        avg_spoof = sum(self.cnn_history) / len(self.cnn_history)

        if (
            avg_spoof >= CNN_SPOOF_THRESHOLD
            or p_spoof >= CNN_INSTANT_BLOCK
        ):

            predicted_class = 1

        else:

            predicted_class = 0

        spoof_confidence = float(
            avg_spoof if predicted_class == 1
            else 1.0 - avg_spoof
        )

        # ==================================================
        # REPLAY / PHONE DETECTION
        #
        # IMPORTANT:
        #
        # Use analysis_frame.
        #
        # Do NOT use the annotated frame.
        # ==================================================

        replay_result = (
            self.replay_detector.detect(
                analysis_frame
            )
        )

        # ==================================================
        # READ REPLAY RESULT
        # ==================================================

        replay_detected = bool(
            replay_result.get(
                "replay",
                False
            )
        )

        phone_detected = bool(
            replay_result.get(
                "phone_detected",
                False
            )
        )

        phone_box = replay_result.get(
            "phone_box",
            None
        )

        device_label = (
            replay_result.get("device") or "PHONE"
        ) + " / SCREEN"

        # ==================================================
        # DRAW PHONE BOX IF AVAILABLE
        # ==================================================

        if phone_box is not None:

            try:

                # replay_detector returns corner coordinates (x1, y1, x2, y2)
                px, py, px2, py2 = (
                    phone_box
                )

                cv2.rectangle(
                    frame,
                    (px, py),
                    (px2, py2),
                    (0, 165, 255),
                    2
                )

                put_text_fit(
                    frame,
                    device_label,
                    (px, py2 + 22),
                    0.5,
                    (0, 165, 255),
                    1
                )

            except Exception:

                pass

        # ==================================================
        # BINARY DECISION
        #
        # 0 = REAL
        # 1 = SPOOF
        # ==================================================

        result = (
            self.decision_engine.decide(
                cnn_prediction=predicted_class,
                replay_detected=replay_detected,
                phone_detected=phone_detected
            )
        )

        # ==================================================
        # GET FINAL BINARY OUTPUT
        # ==================================================

        final_prediction = int(
            result.get(
                "prediction",
                0
            )
        )

        decision_status = (
            result.get(
                "status",
                "REAL"
            )
        )

        reason = (
            result.get(
                "reason",
                "Live hand verified"
            )
        )

        # ==================================================
        # EXTRA SAFETY RULE
        #
        # ANY PHONE OR REPLAY DETECTION
        # MUST ALWAYS BECOME SPOOF.
        #
        # This prevents the CNN from overriding
        # the replay detector.
        # ==================================================

        if (
            phone_detected
            or replay_detected
        ):

            final_prediction = 1

            decision_status = "SPOOF"

            if phone_detected:

                reason = (
                    "Phone/screen replay detected"
                )

            else:

                reason = (
                    "Replay attack detected"
                )

        # ==================================================
        # CNN SPOOF OVERRIDE
        # ==================================================

        if predicted_class == 1:

            final_prediction = 1

            decision_status = "SPOOF"

            reason = (
                "Spoof detector flagged hand"
            )

        # ==================================================
        # SCREEN GUARD + BODY GUARD
        #
        # Screen guard: face/hand shown on a phone, monitor or laptop
        # Body guard  : the hand must belong to the verified person
        # ==================================================

        guard_reason = ""

        if SCREEN_GUARD_ENABLED:

            try:

                sg = self.screen_guard.check(
                    analysis_frame,
                    bbox,
                    (xmin, ymin, xmax, ymax),
                    weak_device=bool(replay_result.get("weak_device", False)),
                    face_count=getattr(self.face_detector, "face_count", 1),
                    second_face_ratio=getattr(self.face_detector, "second_face_ratio", 0.0),
                )

                if sg["blocked"]:
                    guard_reason = sg["reason"]

            except Exception as exc:

                print(f"screen guard error: {exc}")

        if BODY_GUARD_ENABLED and not guard_reason:

            try:

                wrist = hand_landmarks.landmark[0]

                bg = self.body_guard.check(
                    rgb,
                    bbox,
                    (wrist.x * w, wrist.y * h),
                )

                status["body_verdict"] = bg.get("verdict", "")

                if bg["blocked"]:
                    guard_reason = bg["reason"]

            except Exception as exc:

                print(f"body guard error: {exc}")

        if guard_reason:

            final_prediction = 1

            decision_status = "SPOOF"

            reason = guard_reason

        status["guard_reason"] = guard_reason

        # ==================================================
        # GUARANTEE BINARY OUTPUT
        # ==================================================

        if final_prediction == 0:

            decision_status = "REAL"

        else:

            final_prediction = 1

            decision_status = "SPOOF"

        # ==================================================
        # UPDATE STATUS
        # ==================================================

        status["spoof_status"] = (
            decision_status
        )

        status["spoof_reason"] = (
            reason
        )

        status["spoof_confidence"] = (
            spoof_confidence
        )

        status["spoof_score"] = float(avg_spoof)

        status["spoof_threshold"] = float(CNN_SPOOF_THRESHOLD)

        status["replay_score"] = (
            1 if replay_detected else 0
        )

        status["phone_detected"] = (
            phone_detected
        )

        status["binary_prediction"] = (
            final_prediction
        )

        # ==================================================
        # LOG ONLY WHEN STATUS CHANGES
        # ==================================================

        if (
            decision_status
            != self._last_spoof_status
        ):

            if decision_status == "REAL":

                level = "success"

                hand_label = (
                    "Real Hand"
                )

                replay_label = (
                    "Safe"
                )

                decision_label = (
                    "Access Granted"
                )

            else:

                level = "danger"

                hand_label = (
                    "Spoof Hand"
                )

                if phone_detected:

                    replay_label = (
                        "Phone/Screen Attack"
                    )

                elif replay_detected:

                    replay_label = (
                        "Replay Attack"
                    )

                elif guard_reason:

                    replay_label = (
                        "Screen/Body Check"
                    )

                else:

                    replay_label = (
                        "Spoof Detected"
                    )

                decision_label = (
                    "Access Blocked"
                )

            self.log(
                f"{decision_status}: "
                f"{reason}",
                level
            )

            self.record_event(
                self.verified_name,
                self.verified_role,
                "Verified",
                hand_label,
                replay_label,
                decision_label
            )

            self._last_spoof_status = (
                decision_status
            )

        # ==================================================
        # HAND BOX COLOR
        # ==================================================

        if final_prediction == 0:

            box_color = (
                0,
                255,
                0
            )

        else:

            box_color = (
                0,
                0,
                255
            )

        # ==================================================
        # FINAL HAND BOX
        # ==================================================

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            box_color,
            2
        )

        # ==================================================
        # BINARY RESULT DISPLAY
        # ==================================================

        put_text_fit(frame, f"{decision_status}: {reason}", (xmin, max(ymin - 8, 46)), 0.5, box_color, 1)

        # ==================================================
        # REASON DISPLAY
        # ==================================================

        pass

        # ==================================================
        # CNN INFORMATION
        # ==================================================

        pass

        # ==================================================
        # REPLAY INFORMATION
        # ==================================================

        replay_text = (
            "Replay: YES"
            if replay_detected
            else "Replay: NO"
        )

        replay_color = (
            (0, 0, 255)
            if replay_detected
            else (0, 255, 0)
        )

        pass

        # ==================================================
        # PHONE INFORMATION
        # ==================================================

        phone_text = (
            "Phone: YES"
            if phone_detected
            else "Phone: NO"
        )

        phone_color = (
            (0, 0, 255)
            if phone_detected
            else (0, 255, 0)
        )

        pass

        # ==================================================
        # REAL HAND → GESTURE CONTROL
        # ==================================================

        if final_prediction == 0:

            # ------------------------------------------------
            # CLASSIFY GESTURE
            # ------------------------------------------------

            (
                raw_gesture,
                gesture_confidence,
                ix,
                iy
            ) = (
                self.gesture_controller.classify_raw(
                    frame,
                    hand_landmarks.landmark
                )
            )

            # ------------------------------------------------
            # STABLE GESTURE
            # ------------------------------------------------

            stable_gesture = (
                self.gesture_controller
                .update_stable_gesture(
                    raw_gesture
                )
            )

            # ------------------------------------------------
            # EXECUTE ACTION
            # ------------------------------------------------

            action = (
                self.gesture_controller.execute(
                    stable_gesture,
                    ix,
                    iy,
                    frame
                )
            )

            # ------------------------------------------------
            # UPDATE STATUS
            # ------------------------------------------------

            status["gesture_raw"] = (
                raw_gesture
            )

            status["gesture_stable"] = (
                stable_gesture
            )

            status["action"] = (
                action
            )

            # ------------------------------------------------
            # ACTION LOG
            # ------------------------------------------------

            if (
                action != "None"
                and
                action != self._last_action
            ):

                self.log(
                    f"Action: {action}",
                    "action"
                )

            self._last_action = (
                action
            )

            # ------------------------------------------------
            # DISPLAY GESTURE
            # ------------------------------------------------

            draw_status_bar(frame, hud_left, HUD_OK, f"{raw_gesture}  >  {action}", HUD_TEXT)

            # ------------------------------------------------
            # DISPLAY ACTION
            # ------------------------------------------------

            pass

        # ==================================================
        # SPOOF → BLOCK MOUSE
        # ==================================================

        else:

            try:

                self.gesture_controller.clear_buffer()

            except Exception:

                pass

            status["blocked"] = True

            # ------------------------------------------------
            # BLOCK MESSAGE
            # ------------------------------------------------

            draw_status_bar(frame, hud_left, HUD_OK, "Spoof detected - mouse blocked", HUD_BAD)

            # ------------------------------------------------
            # SPOOF MESSAGE
            # ------------------------------------------------

            pass

        # ==================================================
        # RETURN
        # ==================================================

        return frame, status

    # ======================================================
    # GET EVENTS
    # ======================================================

    def get_events(self, limit=15):

        return list(
            self.events
        )[:limit]

    # ======================================================
    # GET ACCESS LOG
    # ======================================================

    def get_access_log(self, limit=100):

        return list(
            self.access_log
        )[:limit]