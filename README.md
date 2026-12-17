# Secure Virtual Mouse — Web Edition

Your original desktop pipeline (face auth → hand tracking → CNN spoof
detection → replay detection → decision engine → gesture-controlled mouse)
wrapped in a Flask + WebSocket web app with a live dashboard, in place of
the OpenCV `imshow` window.

**Important:** this still runs locally on the machine you want to control.
The browser is just the UI — it shows the camera feed and telemetry over
WebSockets, but the server (running on your machine) owns the webcam and
moves your actual mouse cursor, exactly like the original script. It is not
meant to be deployed to a public server (that would move someone else's
mouse from your camera).

## 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`opencv-contrib-python` is required (not plain `opencv-python`) because
`face_auth/face_detector.py` uses `cv2.face.LBPHFaceRecognizer_create()`,
which only ships in the contrib build.

## 2. Add your trained models

Copy your existing project's model artifacts into `models/`:

- `models/spoof_model.keras`
- `models/face_model.yml`
- `models/label_map.npy`

See `models/README.md` for details.

## 3. Check `config.py`

`main.py` imported a `config.py` that wasn't included in what you shared
(it defines gesture cooldowns, smoothing window, etc.). I filled in
reasonable working defaults — open `config.py` and adjust the numbers if
your original project used different tuning.

## 4. Run it

```bash
python app.py
```

Open **http://localhost:5000** in a browser. Click **START SESSION** to
open the camera and begin the authentication → spoof-check → gesture
pipeline; **STOP SESSION** releases the camera.

## What changed vs. the original script

- `main.py`'s single `while True` loop (capture → process → `cv2.imshow` →
  `waitKey`) is now `engine.py`'s `SecureMouseEngine.process_frame()`,
  called once per frame from a background thread in `app.py`. All detection
  logic (face verification frame-count gating, CNN spoof check, replay
  scoring, decision thresholds, gesture classification/cooldowns) is
  unchanged.
- The annotated frame is JPEG-encoded and served as an MJPEG stream at
  `/video_feed` instead of a desktop window.
- Status (face identity, spoof/replay scores, gesture, last action, an
  event log) is pushed to the browser over Socket.IO as `status_update`
  events and rendered on the dashboard.
- `modules/*.py` and `face_auth/face_detector.py` are byte-for-byte what
  you uploaded.

## Project layout

```
app.py                 Flask + Socket.IO server, camera thread, MJPEG route
engine.py               Per-frame pipeline (refactored from main.py's loop)
config.py                Gesture tuning constants (recreated — see above)
modules/
  cnn_detector.py         CNN spoof detector (unchanged)
  replay_detector.py      Optical-flow replay detector (unchanged)
  decision_engine.py      REAL/SPOOF decision logic (unchanged)
  gesture_control.py      Gesture classification + mouse execution (unchanged)
face_auth/
  face_detector.py         LBPH face recognition (unchanged)
models/                   Put your .keras / .yml / .npy files here
templates/index.html      Dashboard page
static/css/style.css      Dashboard styling
static/js/main.js         Socket.IO client + dashboard logic
```
