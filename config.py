"""
config.py

Configuration values for Secure Virtual Mouse
"""

# ==========================================
# GESTURE STABILITY
# ==========================================

# Number of consecutive frames required to confirm a gesture
GESTURE_CONFIRM_FRAMES = 5

# ==========================================
# MOUSE MOVEMENT
# ==========================================

# Ignore a small border around the webcam frame
SCREEN_MARGIN = 0.20   # hand only has to cover the middle 60 % of the camera view to reach every screen corner

# Number of positions used for cursor smoothing
SMOOTH_WINDOW = 4

# ==========================================
# COOLDOWN TIMERS (seconds)
# ==========================================

# Prevent multiple clicks from one gesture
COOLDOWN_LEFT = 0.8

COOLDOWN_RIGHT = 0.8

COOLDOWN_DOUBLE = 1.2

COOLDOWN_SCREENSHOT = 2.0


# ==========================================
# HAND CROP / CNN
# ==========================================

# Pixels added around the MediaPipe hand box before cropping for the CNN.
# collect1.py used 30 px when the dataset was recorded, so the live system
# uses the same value. If your deployed model was trained on crops made with
# a different margin, change it here (one place).
HAND_CROP_MARGIN = 30

# Number of recent frames the CNN spoof probability is averaged over.
CNN_SMOOTH_FRAMES = 7

# Average P(spoof) at or above this => SPOOF.
CNN_SPOOF_THRESHOLD = 0.65   # 0.5 = strictest; 0.65 = best balance on held-out data (see tune_threshold.py)

# A single frame this confident that the hand is a spoof blocks immediately
# (so smoothing can never delay blocking an obvious attack).
CNN_INSTANT_BLOCK = 0.95

# ==========================================
# REPLAY (PHONE / SCREEN) DETECTION
# ==========================================

# Run the YOLO detector every N-th frame (reuses the last result in between).
YOLO_EVERY_N_FRAMES = 3

# YOLO input size. 320 is ~3-4x faster than the default 640 and still finds a phone/screen held up to the camera.
YOLO_IMGSZ = 416

# Send the dashboard status every N-th processed frame (less network work -> smoother video)
STATUS_EMIT_EVERY = 3

# COCO classes treated as a replay device: 67 cell phone, 62 tv/monitor, 63 laptop.
# Remove 62/63 if a monitor/laptop behind you causes false blocks.
REPLAY_CLASSES = {67: "PHONE", 62: "SCREEN", 63: "LAPTOP"}
REPLAY_CONF = 0.25


# ==========================================
# WHICH REAL-vs-SPOOF HAND DETECTOR THE APP USES
# ==========================================

# "features" : brightness-independent texture features + RandomForest
#              (models/spoof_rf_texture.joblib, made by train_feature_model.py).
#              Leave-one-person-out accuracy on dataset2: ~95 %  (CNN: ~90 %).
# "cnn"      : the Keras CNN (modules/cnn_detector.py).
# If the feature model file is missing the app prints a warning and falls back to the CNN.
SPOOF_BACKEND = "features"
FEATURE_MODEL_PATH = "models/spoof_rf_texture.joblib"


# ==========================================
# SCREEN GUARD  (face + hand shown on a phone / monitor / laptop screen)
# ==========================================

SCREEN_GUARD_ENABLED = True

# A face shown on a phone/monitor is usually much smaller than a real face sitting in front of the
# camera. face width / frame width below this => "face too small". The dashboard shows the live value
# (Face size row) so you can see your normal value and adjust this number. Typical real value: 0.15-0.30.
MIN_FACE_WIDTH_RATIO = 0.10

# True  = a face that is too small is blocked (message: move closer to the camera)
# False = only used together with the other screen clues
SMALL_FACE_BLOCKS = True

# "Frame in frame": four straight edges (top/bottom/left/right) tightly around face + hand = phone/monitor frame.
FRAME_CHECK_EVERY_N_FRAMES = 3
FRAME_CHECK_CONFIRM = 2          # consecutive positive checks before blocking

# YOLO weak detection: a phone/monitor with confidence between REPLAY_WEAK_CONF and REPLAY_CONF is not enough
# on its own, but together with a small face or screen edges it blocks.
REPLAY_WEAK_CONF = 0.12

# More than one similarly sized face in view => block (someone else may be present / controlling)
MULTI_FACE_BLOCKS = True
MULTI_FACE_RATIO = 0.60          # second face width >= this x the largest face width


# ==========================================
# BODY GUARD  (is the hand connected to the verified person's body?)
# ==========================================

BODY_GUARD_ENABLED = True
BODY_EVERY_N_FRAMES = 4          # MediaPipe Pose runs every N-th frame (lite model)
BODY_CONFIRM_BAD = 3             # consecutive "not connected" checks before blocking
BODY_CONFIRM_GOOD = 2            # consecutive good checks to clear the block
# What to do when the body cannot be seen well enough to judge (arm out of the camera view):
#   False = allow (default, normal laptop camera usage), True = block
BODY_UNKNOWN_BLOCKS = False
BODY_REACH_FACE_WIDTHS = 4.5     # an arm reaches at most about this many face-widths from the shoulder

# A printed photo of a hand is a sheet of paper: straight edges run around the hand (left, right, bottom, top).
# The guard blocks when at least HAND_SHEET_SIDES of the 4 sides have such an edge (needs FRAME_CHECK_CONFIRM checks in a row).
HAND_SHEET_BLOCKS = True
HAND_SHEET_SIDES = 3
