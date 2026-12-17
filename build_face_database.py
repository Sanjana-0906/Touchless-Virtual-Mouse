"""
build_face_database.py  -  build the SFace face database, optionally with MASKED samples so staff
wearing a surgical mask can still be recognised.

It NEVER overwrites your working database: the result is saved to  models/face_database_new.pkl
(change with --out). Test it, and only then rename it to  face_database.pkl  (keep a backup of the old one).

Photo folder (same layout your old train_face_model.py used):
    face_database/<role>/<person>/*.jpg        e.g. face_database/Doctor/Sanjana B/1.jpg
Optional: real masked photos of a person in a subfolder whose name contains "mask":
    face_database/Doctor/Sanjana B/masked/1.jpg

Run from the project folder:
    python build_face_database.py                       # normal database only (like before)
    python build_face_database.py --synthetic_mask      # also adds artificial surgical-mask versions of every photo
    python build_face_database.py --synthetic_mask --src face_database --out models/face_database_new.pkl

Format written (what face_auth/sface_detector.py reads):  list of {"name", "role", "embedding"(1x128)}.
A person gets one entry for "plain" and one for "mask" (averaged over their photos); the recogniser takes the
best match over all entries, so either a bare or a masked face can match.
"""
import os
import sys
import argparse
import pickle
import numpy as np
import cv2

DETECTOR_MODEL = "models/face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "models/face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.45                         # same as sface_detector.py
EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# SFace's aligned face is always 112x112 with the eyes at y~52 and the mouth at y~92, so a mask drawn on the
# ALIGNED crop always sits in the right place (covers nose tip, mouth and chin, leaves the eyes visible).
MASK_POLY = np.array([[12, 62], [56, 57], [100, 62], [106, 80], [100, 100], [82, 111], [56, 112],
                      [30, 111], [12, 100], [6, 80]], np.int32)
MASK_COLOURS_BGR = [(215, 190, 150),     # light blue surgical
                    (235, 235, 235),     # white
                    (90, 90, 90)]        # dark / black


def add_synthetic_mask(aligned_bgr, colour):
    out = aligned_bgr.copy()
    cv2.fillPoly(out, [MASK_POLY], colour)
    # pleats + ear-loop hint so it does not look like a flat sticker
    for yy in (72, 84, 96):
        cv2.line(out, (14, yy), (98, yy + 2), tuple(int(c * 0.85) for c in colour), 1)
    cv2.line(out, (6, 80), (0, 70), (200, 200, 200), 1)
    cv2.line(out, (106, 80), (111, 70), (200, 200, 200), 1)
    return cv2.GaussianBlur(out, (3, 3), 0)


def largest_face(detector, img):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda f: float(f[2]) * float(f[3]))


def collect_images(src):
    """yield (role, person, variant, path)  variant = 'plain' or 'mask' (real masked photos)."""
    for role in sorted(os.listdir(src)):
        rp = os.path.join(src, role)
        if not os.path.isdir(rp):
            continue
        for person in sorted(os.listdir(rp)):
            pp = os.path.join(rp, person)
            if not os.path.isdir(pp):
                continue
            for dirpath, _, files in os.walk(pp):
                variant = "mask" if "mask" in os.path.relpath(dirpath, pp).lower() else "plain"
                for f in sorted(files):
                    if f.lower().endswith(EXTS):
                        yield role, person, variant, os.path.join(dirpath, f)


def build(detector, recognizer, src, synthetic_mask=False, max_images=0, log=print):
    feats = {}          # (role, person, variant) -> [embeddings]
    skipped = 0
    count = {}
    items = list(collect_images(src))
    has_real_mask = {(r, p) for r, p, v, _ in items if v == "mask"}
    for role, person, variant, path in items:
        key0 = (role, person)
        if max_images and count.get(key0, 0) >= max_images:
            continue
        img = cv2.imread(path)
        if img is None:
            skipped += 1
            continue
        face = largest_face(detector, img)
        if face is None:
            log(f"  no face found: {path}")
            skipped += 1
            continue
        count[key0] = count.get(key0, 0) + 1
        aligned = recognizer.alignCrop(img, face)
        feats.setdefault((role, person, variant), []).append(
            recognizer.feature(aligned).astype(np.float32).reshape(-1))
        if synthetic_mask and variant == "plain" and (role, person) not in has_real_mask:
            for col in MASK_COLOURS_BGR:
                masked = add_synthetic_mask(aligned, col)
                feats.setdefault((role, person, "mask"), []).append(
                    recognizer.feature(masked).astype(np.float32).reshape(-1))
    db = []
    for (role, person, variant), lst in sorted(feats.items()):
        emb = np.mean(lst, axis=0).astype(np.float32).reshape(1, -1)
        db.append({"name": person, "role": role, "embedding": emb, "variant": variant, "n_samples": len(lst)})
    return db, skipped


def self_check(recognizer, db, log=print):
    """how well do entries of the same person agree, and how close is the nearest OTHER person?"""
    people = sorted(set(e["name"] for e in db))
    log(f"\n{'person':22s}{'plain<->mask (own)':>22s}{'closest OTHER person':>24s}   verdict")
    for p in people:
        own = [e for e in db if e["name"] == p]
        other = [e for e in db if e["name"] != p]
        plain = [e for e in own if e["variant"] == "plain"]
        mask = [e for e in own if e["variant"] == "mask"]
        own_sc = (float(recognizer.match(plain[0]["embedding"], mask[0]["embedding"], cv2.FaceRecognizerSF_FR_COSINE))
                  if plain and mask else float("nan"))
        worst = max((float(recognizer.match(m["embedding"], o["embedding"], cv2.FaceRecognizerSF_FR_COSINE))
                     for m in own for o in other), default=float("nan"))
        if not other:
            log(f"{p:22s}{own_sc:22.3f}{'n/a (only 1 person)':>24s}   OK (cannot compare with anyone else)")
            continue
        ok = (worst < THRESHOLD)
        log(f"{p:22s}{own_sc:22.3f}{worst:24.3f}   {'OK' if ok else 'RISK: another person scores above ' + str(THRESHOLD)}")
    log(f"\n(threshold {THRESHOLD}: a person's own mask<->plain score should be well above it, "
        f"and the closest OTHER person well below it)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="face_database")
    ap.add_argument("--out", default="models/face_database_new.pkl")
    ap.add_argument("--synthetic_mask", action="store_true")
    ap.add_argument("--max_images", type=int, default=0)
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        sys.exit(f"Folder not found: {args.src}  (expected {args.src}/<role>/<person>/*.jpg)")
    detector = cv2.FaceDetectorYN.create(DETECTOR_MODEL, "", (320, 320), 0.9, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_MODEL, "")

    db, skipped = build(detector, recognizer, args.src, args.synthetic_mask, args.max_images)
    if not db:
        sys.exit("No faces found - check the folder layout and photos.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(db, fh)

    print(f"\n{'person':22s}{'role':12s}{'variant':9s}{'samples':>8s}")
    for e in db:
        print(f"{e['name']:22s}{e['role']:12s}{e['variant']:9s}{e['n_samples']:8d}")
    print(f"\nsaved {args.out}  ({len(db)} entries, {skipped} images skipped)")
    self_check(recognizer, db)
    print("\nNEXT: copy models/face_database.pkl to a backup, then rename the new file to face_database.pkl and "
          "restart the app. If anything is worse, put the backup back.")


if __name__ == "__main__":
    main()