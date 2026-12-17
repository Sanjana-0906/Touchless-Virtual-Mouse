"""
train_feature_model.py

Trains the FINAL feature-based spoof detector on ALL persons of dataset2 and saves it for the app.
(The honest accuracy estimate for this model is the leave-one-person-out result from
features_lopo.py - a model trained on everyone has no held-out person to be tested on.)

Run from the project folder (needs the dataset2 folder):
    python train_feature_model.py                      # recommended: brightness/colour-free features
    python train_feature_model.py --groups all         # also uses colour (less defensible)

Output:
    models/spoof_rf_texture.joblib        <- used by the app (config.SPOOF_BACKEND = "features")
    results/feature_importance.csv / .png <- which cues matter (good figure for the paper)
"""
import os
import glob
import argparse
import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

from modules.spoof_features import features, cols, NAMES, PRESETS, IMG

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="dataset2")
ap.add_argument("--groups", default="texture", choices=list(PRESETS))
ap.add_argument("--trees", type=int, default=300)
ap.add_argument("--out", default="")
ap.add_argument("--max_per_folder", type=int, default=0)
args = ap.parse_args()

MIN_SIDE = 48
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
out_path = args.out or ("models/spoof_rf_texture.joblib" if args.groups == "texture"
                        else f"models/spoof_rf_{args.groups}.joblib")

SOURCES = [("real", os.path.join(args.root, "real"), 0),
           ("printed", os.path.join(args.root, "spoof", "printed"), 1),
           ("replay", os.path.join(args.root, "spoof", "replay"), 1)]
F, y = [], []
for cat, folder, label in SOURCES:
    for d in sorted(glob.glob(os.path.join(folder, "*_s*"))):
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        if args.max_per_folder:
            files = files[:args.max_per_folder]
        n = 0
        for p in files:
            img = cv2.imread(p)
            if img is None or min(img.shape[:2]) < MIN_SIDE:
                continue
            s = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
            F.append(features(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), s))
            y.append(label)
            n += 1
        print(f"  {cat:8s} {os.path.basename(d):8s} {n}")
F, y = np.array(F), np.array(y)
groups = PRESETS[args.groups]
c = cols(groups)
print(f"\n{len(F)} images, {len(c)} features, groups={groups}")

rf = RandomForestClassifier(args.trees, random_state=42, n_jobs=-1, min_samples_leaf=2, class_weight="balanced")
rf.fit(F[:, c], y)
joblib.dump({"model": rf, "groups": groups, "names": [NAMES[i] for i in c]}, out_path, compress=3)
print("saved", out_path, f"({os.path.getsize(out_path)/1e6:.1f} MB)")

imp = rf.feature_importances_
order = np.argsort(imp)[::-1]
with open("results/feature_importance.csv", "w") as fh:
    fh.write("feature,importance\n")
    for i in order:
        fh.write(f"{NAMES[c[i]]},{imp[i]:.5f}\n")
top = order[:15][::-1]
plt.figure(figsize=(6, 5))
plt.barh([NAMES[c[i]] for i in top], imp[top])
plt.xlabel("importance"); plt.title("Which cues separate real from spoof")
plt.tight_layout(); plt.savefig("results/feature_importance.png", dpi=300)
print("top cues:", ", ".join(NAMES[c[i]] for i in order[:8]))
