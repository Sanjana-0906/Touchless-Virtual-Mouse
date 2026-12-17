"""
app.py

Secure Touchless Virtual Mouse with Multi-Layer Authentication — Healthcare

Touchless flow: open the app -> the camera loop starts automatically (no
button) -> face auth (YuNet+SFace) -> hand anti-spoof -> gesture control.

This file is ONLY the Flask/web glue. It does not reimplement any of the
CV/ML pipeline: engine.py drives modules/*.py and face_auth/sface_detector.py
exactly as your main.py called them.

Run:
    python app.py
Then open:
    http://localhost:5000
"""

import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, render_template, jsonify, redirect, url_for, request, abort
from flask_socketio import SocketIO

from config import STATUS_EMIT_EVERY
from engine import SecureMouseEngine

app = Flask(__name__)
# Random per-run key (no hard-coded secret in source).
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or os.urandom(24).hex()

# SECURITY: this app controls the real mouse and streams the camera, so it must
# only be reachable from this machine and from pages served by itself.
HOST = "127.0.0.1"
PORT = 5000
ALLOWED_ORIGINS = [f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"]
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}

socketio = SocketIO(app, async_mode="threading", cors_allowed_origins=ALLOWED_ORIGINS)


@app.before_request
def _local_only_guard():
    """Reject requests with a foreign Host header (DNS-rebinding) and
    state-changing requests that come from another website (CSRF)."""
    if request.host not in ALLOWED_HOSTS:
        abort(403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("Origin")
        if origin and origin not in ALLOWED_ORIGINS:
            abort(403)

engine = SecureMouseEngine()

_lock = threading.Lock()
_latest_jpeg = None
_capture_thread = None
_running = False
_camera_error = None
_halted = False   # set by /logout - prevents auto-start until manually resumed


def _placeholder_jpeg(message):
    img = np.zeros((480, 640, 3), dtype="uint8")
    cv2.putText(img, message, (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


class _FrameGrabber(threading.Thread):
    """Reads the camera as fast as it delivers frames and keeps ONLY the newest one.
    Without this, frames pile up in the driver buffer while the (slower) AI pipeline runs and the
    video + mouse become seconds behind reality (that is the 'lag' and 'hanging')."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._fresh = False
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            ret, f = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            with self._lock:
                self._frame = f
                self._fresh = True

    def read(self):
        with self._lock:
            if not self._fresh:
                return None
            self._fresh = False
            return self._frame


def capture_loop():
    global _latest_jpeg, _running, _camera_error

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        _camera_error = "Cannot open camera (index 0)."
        with _lock:
            _latest_jpeg = _placeholder_jpeg("Camera not available")
        _running = False
        socketio.emit("engine_error", {"message": _camera_error})
        return

    _camera_error = None

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    grabber = _FrameGrabber(cap)
    grabber.start()
    n_frames = 0

    while _running:
        frame = grabber.read()
        if frame is None:
            time.sleep(0.005)
            continue

        frame = cv2.flip(frame, 1)

        try:
            annotated, status = engine.process_frame(frame)
        except Exception as exc:
            annotated = frame
            status = {"error": str(exc)}

        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with _lock:
                _latest_jpeg = buf.tobytes()

        n_frames += 1
        if n_frames % STATUS_EMIT_EVERY == 0:
            status["engine_ready"] = engine.ready
            status["engine_error"] = engine.init_error
            socketio.emit("status_update", status)

    grabber.stop_flag = True
    grabber.join(timeout=1.0)
    cap.release()


def gen_mjpeg():
    while True:
        with _lock:
            frame = _latest_jpeg
        if frame is None:
            frame = _placeholder_jpeg("Starting camera...")
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)


# ----------------------------------------------------------------------
# PAGES
# ----------------------------------------------------------------------

@app.route("/")
def dashboard():
    global _halted
    halted = _halted
    _halted = False  # only suppress auto-start for the redirect right after logout
    return render_template(
        "dashboard.html",
        engine_ready=engine.ready,
        engine_error=engine.init_error,
        halted=halted,
        active_page="dashboard",
    )


@app.route("/activity-log")
def activity_log():
    return render_template(
        "activity_log.html",
        log=engine.get_access_log(limit=200),
        active_page="activity-log",
    )


@app.route("/about")
def about():
    return render_template("about.html", active_page="about")


@app.route("/logout", methods=["POST"])
def logout():
    global _running, _halted
    _running = False
    engine.reset_session()
    _halted = True
    return redirect(url_for("dashboard"))


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------

@app.route("/video_feed")
def video_feed():
    return Response(gen_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/start", methods=["POST"])
def api_start():
    global _capture_thread, _running
    if not engine.ready:
        return jsonify({"ok": False, "error": engine.init_error or "Engine not ready"}), 500
    if _running:
        return jsonify({"ok": True, "already_running": True})
    _running = True
    _capture_thread = threading.Thread(target=capture_loop, daemon=True)
    _capture_thread.start()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    global _running
    _running = False
    return jsonify({"ok": True})


@app.route("/api/access-log")
def api_access_log():
    return jsonify({"log": engine.get_access_log(limit=200)})


@app.route("/api/status")
def api_status():
    return jsonify({
        "running": _running,
        "engine_ready": engine.ready,
        "engine_error": engine.init_error,
        "camera_error": _camera_error,
    })


if __name__ == "__main__":
    socketio.run(app, host=HOST, port=PORT, debug=False, allow_unsafe_werkzeug=True)
