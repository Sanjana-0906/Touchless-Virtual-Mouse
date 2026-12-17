"""
capture_masked.py  -  takes ~40 photos of you WITH your mask from the webcam (about 12 seconds).

Run from the project folder:
    python capture_masked.py --role Doctor --name "Sanjana B"            (with mask)
    python capture_masked.py --role Nurse  --name "Friend Name" --plain   (no mask, for a new person)

1. A camera window opens. Put your mask on and look at the camera, light on your face (not behind you).
2. Press the  S  key to start. It saves a photo every 0.3 seconds.
3. While it saves: slowly turn your head a little left, right, up, down. Keep the mask on.
4. It closes by itself when done (or press Q to stop).

Photos go to  face_database/<role>/<name>/masked/   -  then run:
    python face_auth/build_face_database.py --synthetic_mask
"""
import os
import sys
import time
import argparse
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--role", default="Doctor")
ap.add_argument("--name", default="Sanjana B")
ap.add_argument("--root", default="face_database")
ap.add_argument("--count", type=int, default=40)
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--plain", action="store_true", help="take normal photos WITHOUT a mask (saved in the person's own folder)")
args = ap.parse_args()

folder = os.path.join(args.root, args.role, args.name) if args.plain else os.path.join(args.root, args.role, args.name, "masked")
os.makedirs(folder, exist_ok=True)
start_no = len([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))])

cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    sys.exit("Cannot open the camera. Close the dashboard / other apps that use it, then try again.")

saved, recording, last = 0, False, 0.0
print(f"Saving to: {os.path.abspath(folder)}")
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    frame = cv2.flip(frame, 1)
    show = frame.copy()
    msg = (f"Saving {saved}/{args.count} - turn your head slowly" if recording
           else ("NO mask, face the light. Press S to start, Q to quit" if args.plain else "Mask ON, face the light. Press S to start, Q to quit"))
    cv2.rectangle(show, (0, 0), (show.shape[1], 34), (40, 30, 20), -1)
    cv2.putText(show, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("Capture masked face", show)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27):
        break
    if k == ord("s"):
        recording = True
    if recording and time.time() - last >= 0.3:
        cv2.imwrite(os.path.join(folder, f"{'img' if args.plain else 'mask'}_{start_no + saved:03d}.jpg"), frame)   # un-mirrored? saved as shown
        saved += 1
        last = time.time()
        if saved >= args.count:
            break
cap.release()
cv2.destroyAllWindows()
print(f"Done: {saved} photos saved in {folder}")