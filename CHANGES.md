# Patch notes

1. app.py: server binds to 127.0.0.1 only; CORS limited to localhost; Host/Origin guard (blocks LAN, DNS-rebinding and cross-site POSTs); /logout is POST-only (base.html now uses a form button); random SECRET_KEY.
2. engine.py: phone/screen box drawn from (x1,y1,x2,y2) corners (was treated as x,y,w,h).
3. modules/gesture_control.py: pyautogui.FAILSAFE=False, PAUSE=0 (corner clicks no longer crash the loop).
4. engine.py + modules/cnn_detector.py: CNN P(spoof) averaged over last 7 frames (config.CNN_SMOOTH_FRAMES); a single frame >=0.95 still blocks instantly.
5. face_auth/sface_detector.py: largest face is used instead of faces[0].
6. config.py HAND_CROP_MARGIN=30 (matches collect1.py); engine uses it.
7. Per-frame debug prints removed; YOLO runs every 2nd frame (config.YOLO_EVERY_N_FRAMES); CNN called directly (model(x, training=False)).
8. modules/replay_detector.py: tv(62) and laptop(63) now count as replay devices with phone(67). Edit config.REPLAY_CLASSES to remove them if a monitor behind you causes false blocks.

Things to check on your machine:
- HAND_CROP_MARGIN: if your deployed CNN was trained on crops with a different margin than 30, change it in config.py.
- FAILSAFE is off: use the Logout button / Ctrl+C in the terminal to stop.
- Open the dashboard at http://127.0.0.1:5000 or http://localhost:5000 (other addresses are now refused on purpose).

## Update: feature-based spoof detector (leave-one-person-out ~95 % vs CNN ~90 %)
9. modules/spoof_features.py (NEW)  shared brightness-independent feature extractor (training + live use the same code).
10. modules/feature_detector.py (NEW)  RandomForest detector, same interface as CNNDetector.
11. train_feature_model.py (NEW)  trains the final model on dataset2 -> models/spoof_rf_texture.joblib (+ results/feature_importance.csv/png).
12. config.py: SPOOF_BACKEND = "features" | "cnn", FEATURE_MODEL_PATH.
13. engine.py: uses the feature detector when the model file exists, otherwise prints a warning and falls back to the CNN.
14. feature_detector.py: live crop goes through the same JPEG round-trip (quality 95) as the saved training images.
15. engine.py: on-screen text can no longer run off the frame (put_text_fit); the PHONE / SCREEN / LAPTOP label is drawn under the device box so it does not collide with the Prediction text; "CNN" wording replaced by "Spoof model" / "Spoof detector flagged hand" (engine.py, modules/decision_engine.py, templates/about.html).
