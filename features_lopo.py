"""
features_lopo.py  -  brightness-independent "recapture" features + leave-one-PERSON-out

Idea: a printed / on-screen hand is a re-photographed image, so it is usually blurrier, has
different noise, different frequency content (moire) and a flat paper/screen surround.
Those cues can be measured WITHOUT using brightness or colour. This script computes them
for dataset2 (fast, no GPU), runs the same leave-one-person-out test as train_loo.py and
compares against the colour-only baseline (and optionally fuses with your trained CNN).

Run from the project folder (same place as train_loo.py):
    python features_lopo.py                         # features only, ~2-4 minutes
    python features_lopo.py --cnn_prefix loo        # also fuse with models/loo_fold_pX.keras
    python features_lopo.py --cnn_prefix loo_norm   # (norm / both models are normalised automatically)

Output: table on screen + results/feat_lopo_summary.csv
"""
import os
import glob
import json
import csv
import argparse
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="dataset2")
ap.add_argument("--trees", type=int, default=300)
ap.add_argument("--cnn_prefix", default="", help="loo | loo_blur | loo_norm | loo_both  (optional fusion)")
ap.add_argument("--max_per_folder", type=int, default=0)
args = ap.parse_args()

IMG, MIN_SIDE, SEED = 128, 48, 42
os.makedirs("results", exist_ok=True)

# ------------------------------------------------------------------ features
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_yy, _xx = np.mgrid[-IMG // 2:IMG // 2, -IMG // 2:IMG // 2]
_R = np.sqrt(_xx ** 2 + _yy ** 2)
_WIN = np.outer(np.hanning(IMG), np.hanning(IMG)).astype(np.float32)
_BANDS = [2, 6, 12, 20, 32, 45, 64]
_BORDER = np.zeros((IMG, IMG), bool)
_BORDER[:12] = _BORDER[-12:] = True
_BORDER[:, :12] = _BORDER[:, -12:] = True

GROUPS = {"sharp": 6, "freq": 8, "noise": 2, "lbp": 10, "dist": 5, "border": 3, "contrast": 1, "colour": 5}
OFFS, o = {}, 0
for k, v in GROUPS.items():
    OFFS[k] = (o, o + v)
    o += v
NFEAT = o


def lbp_hist(g):
    c = g[1:-1, 1:-1]
    nb = [g[0:-2, 0:-2], g[0:-2, 1:-1], g[0:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, 0:-2], g[1:-1, 0:-2]]
    code = np.zeros(c.shape, np.uint8)
    for i, n in enumerate(nb):
        code |= ((n >= c).astype(np.uint8) << i)
    rot = ((code << 1) | (code >> 7)).astype(np.uint8)
    trans = _POP[code ^ rot]
    label = np.where(trans <= 2, _POP[code], 9)
    return np.bincount(label.ravel(), minlength=10)[:10] / label.size


def features(gray, bgr):
    g = gray.astype(np.float32)
    sd = g.std()
    n = (g - g.mean()) / (sd + 1e-3)                       # brightness / contrast invariant copy
    f = []
    # --- sharpness (relative to contrast)
    lap = cv2.Laplacian(n, cv2.CV_32F)
    gx, gy = cv2.Sobel(n, cv2.CV_32F, 1, 0), cv2.Sobel(n, cv2.CV_32F, 0, 1)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    lap_b = cv2.Laplacian(cv2.GaussianBlur(n, (0, 0), 1.5), cv2.CV_32F)
    f += [np.log1p(lap.var()), gm.mean(), *np.percentile(gm, [50, 90, 99]),
          np.log((lap.var() + 1e-6) / (lap_b.var() + 1e-6))]
    # --- frequency content
    P = np.abs(np.fft.fftshift(np.fft.fft2(n * _WIN))) ** 2
    tot = P[_R >= 2].sum() + 1e-9
    bands = [P[(_R >= a) & (_R < b)].sum() / tot for a, b in zip(_BANDS[:-1], _BANDS[1:])]
    hi = P[_R >= 20]
    f += bands + [np.log((sum(bands[3:]) + 1e-9) / (sum(bands[:3]) + 1e-9)), np.log(hi.max() / (hi.mean() + 1e-9))]
    # --- sensor / re-capture noise
    res = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    f += [np.log(res.std() / (sd + 1e-3) + 1e-6), np.abs(res).mean() / (sd + 1e-3)]
    # --- local texture (LBP is unchanged by brightness)
    f += list(lbp_hist(gray))
    # --- intensity distribution shape + edges
    z = n.ravel()
    hist = np.histogram(g, 32, (0, 256))[0] / g.size
    med = np.median(gray)
    edges = cv2.Canny(gray, max(5, 0.66 * med), max(15, 1.33 * med))
    f += [float(((z) ** 3).mean()), float(((z) ** 4).mean()), float(-(hist[hist > 0] * np.log(hist[hist > 0])).sum()),
          float((edges > 0).mean()), float(np.percentile(z, 95) - np.percentile(z, 5))]
    # --- surround (paper / screen backgrounds are flat)
    f += [n[_BORDER].std() / (n.std() + 1e-6), float(n[_BORDER].mean()), gm[_BORDER].mean() / (gm.mean() + 1e-6)]
    # --- contrast and colour (kept separate so they can be switched off)
    f += [np.log(sd + 1e-3)]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f += [bgr[..., 0].mean(), bgr[..., 1].mean(), bgr[..., 2].mean(), hsv[..., 1].mean(), hsv[..., 2].mean()]
    out = np.array(f, np.float32)
    assert len(out) == NFEAT, (len(out), NFEAT)
    return out


# ------------------------------------------------------------------ load
SOURCES = [("real", os.path.join(args.root, "real"), 0),
           ("printed", os.path.join(args.root, "spoof", "printed"), 1),
           ("replay", os.path.join(args.root, "spoof", "replay"), 1)]
F, y, person, attack, light, grays = [], [], [], [], [], []
print("Computing features ...")
for cat, folder, label in SOURCES:
    for d in sorted(glob.glob(os.path.join(folder, "*_s*"))):
        if not os.path.isdir(d):
            continue
        pid = os.path.basename(d).split("_s")[0]
        mp = os.path.join(d, "meta.json")
        if os.path.exists(mp):
            lt = "night" if "night" in json.load(open(mp)).get("condition", "").lower() else "day"
        else:
            lt = "night" if os.path.basename(d).lower().endswith("s02") else "day"
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        if args.max_per_folder:
            files = files[:args.max_per_folder]
        cnt = 0
        for p in files:
            img = cv2.imread(p)
            if img is None or min(img.shape[:2]) < MIN_SIDE:
                continue
            s = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)   # same as train_loo.py
            gy_ = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
            F.append(features(gy_, s)); grays.append(gy_)
            y.append(label); person.append(pid); attack.append(cat); light.append(lt)
            cnt += 1
        print(f"  {cat:8s} {os.path.basename(d):8s} {lt:6s} {cnt}")
F, y = np.array(F), np.array(y)
person, attack, light = map(np.array, (person, attack, light))
grays = np.array(grays, np.uint8)
persons = sorted(set(person.tolist()))
print(f"\n{len(F)} images, persons {persons}")


# ------------------------------------------------------------------ metrics (same as train_loo.py)
def eer_of(yt, s):
    fpr, tpr, _ = roc_curve(yt, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + (1 - tpr)[i]) / 2)


def metrics(yt, score, att, lt):
    pred = (score >= 0.5).astype(int)
    real = yt == 0
    o = {"accuracy": float((pred == yt).mean()), "BPCER": float((pred[real] == 1).mean()),
         "APCER": float((pred[~real] == 0).mean()), "AUC": float(roc_auc_score(yt, score)), "EER": eer_of(yt, score)}
    o["ACER"] = (o["APCER"] + o["BPCER"]) / 2
    for l in ("day", "night"):
        m = real & (lt == l)
        o[f"BPCER_{l}"] = float((pred[m] == 1).mean()) if m.any() else float("nan")
    for a in ("printed", "replay"):
        m = att == a
        o[f"APCER_{a}"] = float((pred[m] == 0).mean()) if m.any() else float("nan")
    return o


CONFIGS = {
    "colour_only (train_loo baseline)": ["colour"],
    "texture (no colour, no brightness)": ["sharp", "freq", "noise", "lbp", "dist"],
    "texture + contrast": ["sharp", "freq", "noise", "lbp", "dist", "contrast"],
    "texture + surround": ["sharp", "freq", "noise", "lbp", "dist", "border"],
    "texture + surround + contrast": ["sharp", "freq", "noise", "lbp", "dist", "border", "contrast"],
    "everything incl. colour": list(GROUPS.keys()),
}


def cols(groups):
    return np.concatenate([np.arange(*OFFS[g]) for g in groups])


# optional CNN scores from the already trained fold models
cnn_score = {}
if args.cnn_prefix:
    import tensorflow as tf
    use_norm = ("norm" in args.cnn_prefix) or ("both" in args.cnn_prefix)
    for p in persons:
        path = f"models/{args.cnn_prefix}_fold_{p}.keras"
        if not os.path.exists(path):
            print("missing", path, "-> no fusion for", p)
            continue
        m = tf.keras.models.load_model(path)
        idx = np.where(person == p)[0]
        x = grays[idx].astype(np.float32) / 255.0
        if use_norm:
            x = (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-3)
        cnn_score[p] = m.predict(x[..., None], batch_size=128, verbose=0)[:, 1]
    print("CNN fold models loaded for:", sorted(cnn_score))

KEYS = ["accuracy", "APCER", "BPCER", "ACER", "AUC", "EER", "BPCER_day", "BPCER_night"]
rows, summary, per_person = [], [], {}
for name, groups in list(CONFIGS.items()):
    variants = [(name, None)]
    if cnn_score and len(cnn_score) == len(persons) and name != "colour_only (train_loo baseline)":
        variants.append((name + "  + CNN average", cnn_score))
    for vname, fuse in variants:
        res = {}
        for tp in persons:
            tr, te = np.where(person != tp)[0], np.where(person == tp)[0]
            rf = RandomForestClassifier(args.trees, random_state=SEED, n_jobs=-1, min_samples_leaf=2,
                                        class_weight="balanced")
            rf.fit(F[tr][:, cols(groups)], y[tr])
            s = rf.predict_proba(F[te][:, cols(groups)])[:, 1]
            if fuse is not None:
                s = (s + fuse[tp]) / 2.0
            res[tp] = metrics(y[te], s, attack[te], light[te])
            rows.append([vname, tp] + [res[tp][k] for k in KEYS])
        per_person[vname] = res
        summary.append((vname, {k: (np.nanmean([res[p][k] for p in persons]), np.nanstd([res[p][k] for p in persons]))
                                for k in KEYS}))

print("\n" + "=" * 150)
print("LEAVE-ONE-PERSON-OUT, mean +- std over the 4 held-out persons (threshold 0.5)")
print("=" * 150)
print(f"{'features':46s}" + "".join(f"{k:>15s}" for k in KEYS))
for name, s in summary:
    print(f"{name:46s}" + "".join(f"{s[k][0]:8.3f}+-{s[k][1]:.3f}" for k in KEYS))
best = min((s for s in summary if "colour_only" not in s[0]), key=lambda t: t[1]["ACER"][0])
print(f"\nPer-person detail for the best configuration by ACER:  {best[0]}")
print(f"{'person':8s}" + "".join(f"{k:>13s}" for k in KEYS))
for p in persons:
    print(f"{p:8s}" + "".join(f"{per_person[best[0]][p][k]:13.3f}" for k in KEYS))
with open("results/feat_lopo_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["features", "person"] + KEYS)
    w.writerows(rows)
print("\nSaved results/feat_lopo_summary.csv")