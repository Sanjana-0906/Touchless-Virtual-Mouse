"""
capture_attack.py  -  records NEW hand images for the spoof model (the same way the original dataset was recorded).

Use it for the attack the model missed (a big printed hand photo held next to your face), and for a few real-hand
samples in the same light, then retrain with  python train_feature_model.py

Run from the project folder (close the dashboard first, only one program can use the camera):

    python capture_attack.py --category printed --person p5        <- hold the printed hand photo up
    python capture_attack.py --category real    --person p5        <- show your REAL hand (same room, same light)
    python capture_attack.py --category replay  --person p5        <- hand video on a phone / monitor

Press S to start saving, Q to stop. It saves the hand crop (30 px margin, JPEG) every 3rd frame, up to --count images
into  dataset2/<real | spoof/printed | spoof/replay>/<person>_sN/   (N goes up by itself, so nothing is overwritten).
Tips: move the picture / hand slowly, turn it a little, change the distance, tilt it, vary the light.
"""
import os
import sys
import argparse
import cv2
import mediapipe as mp

ap = argparse.ArgumentParser()
ap.add_argument("--category", choices=["real", "printed", "replay"], required=True)
ap.add_argument("--person", default="p5")
ap.add_argument("--root", default="dataset2")
ap.add_argument("--count", type=int, default=400)
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--every", type=int, default=3)
args = ap.parse_args()

base = os.path.join(args.root, "real") if args.category == "real" else os.path.join(args.root, "spoof", args.category)
os.makedirs(base, exist_ok=True)
n = 1
while os.path.exists(os.path.join(base, f"{args.person}_s{n}")):
    n += 1
folder = os.path.join(base, f"{args.person}_s{n}")
os.makedirs(folder)

hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                 min_detection_confidence=0.7, min_tracking_confidence=0.7)
cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    sys.exit("Cannot open the camera. Close the dashboard / other apps that use it, then try again.")

print(f"Saving to {os.path.abspath(folder)}   (S = start, Q = stop)")
recording, saved, frames = False, 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    show = frame.copy()
    crop = None
    if res.multi_hand_landmarks:
        xs = [int(p.x * w) for p in res.multi_hand_landmarks[0].landmark]
        ys = [int(p.y * h) for p in res.multi_hand_landmarks[0].landmark]
        x1, y1 = max(min(xs) - 30, 0), max(min(ys) - 30, 0)
        x2, y2 = min(max(xs) + 30, w), min(max(ys) + 30, h)
        if x2 > x1 and y2 > y1:
            crop = frame[y1:y2, x1:x2]
            cv2.rectangle(show, (x1, y1), (x2, y2), (0, 200, 0), 2)
    frames += 1
    if recording and crop is not None and frames % max(1, args.every) == 0:
        cv2.imwrite(os.path.join(folder, f"{saved:04d}.jpg"), crop)          # default JPEG quality 95
        saved += 1
    msg = (f"{args.category}: saved {saved}/{args.count}" if recording
           else f"{args.category}: press S to start, Q to quit") + ("" if crop is not None else "   (no hand seen)")
    cv2.rectangle(show, (0, 0), (w, 30), (40, 30, 20), -1)
    cv2.putText(show, msg, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("Capture attack / real hand", show)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27) or saved >= args.count:
        break
    if k == ord("s"):
        recording = True
cap.release()
cv2.destroyAllWindows()
print(f"Done: {saved} images in {folder}")