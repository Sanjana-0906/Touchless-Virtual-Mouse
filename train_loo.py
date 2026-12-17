"""
train_loo.py v2 - Leave-one-person-out training/testing of the grayscale hand spoof CNN.
Usage:
  python train_loo.py p4                  -> fold p4, baseline mode
  python train_loo.py p4 --mode=blur      -> + blur/rescale augmentation on ALL training images
  python train_loo.py p4 --mode=norm      -> per-image brightness/contrast normalisation
  python train_loo.py p4 --mode=both      -> blur augmentation + normalisation
  python train_loo.py --mode=blur         -> all folds of that mode
  python train_loo.py --final --mode=both -> final model on ALL persons
"""
import os, sys, glob, json, random, csv
import numpy as np
import cv2
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import Sequence, to_categorical

# ---------------- SETTINGS ----------------
ROOT = "dataset2"
IMG = 128
BATCH = 32
MAX_EPOCHS = 25
MIN_SIDE = 48
TRAIN_END = 0.83
VAL_START = 0.85
SEED = 42

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

args = sys.argv[1:]
do_final = "--final" in args
mode = next((a.split("=")[1] for a in args if a.startswith("--mode=")), "base")
if mode not in ("base", "blur", "norm", "both"):
    raise SystemExit("mode must be base, blur, norm or both")
only = [a for a in args if a.startswith("p")]
BLUR_AUG = mode in ("blur", "both")
NORM = mode in ("norm", "both")
PREFIX = "loo" if mode == "base" else f"loo_{mode}"
FINAL_OUT = f"models/spoof_model_gray_{mode}_final.keras"
print(f"MODE = {mode}  (blur augmentation: {BLUR_AUG}, per-image normalisation: {NORM})")

# ---------------- LOAD DATA ----------------
SOURCES = [("real", os.path.join(ROOT, "real"), 0),
           ("printed", os.path.join(ROOT, "spoof", "printed"), 1),
           ("replay", os.path.join(ROOT, "spoof", "replay"), 1)]

X, y, person, attack, light, pos, colour = [], [], [], [], [], [], []
print("Loading images...")
for cat, folder, label in SOURCES:
    for d in sorted(glob.glob(os.path.join(folder, "*_s*"))):
        if not os.path.isdir(d):
            continue
        pid = os.path.basename(d).split("_s")[0]
        cond = ""
        mp = os.path.join(d, "meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                cond = json.load(f).get("condition", "")
        lt = "night" if "night" in cond.lower() else "day"
        smalls = []
        for p in sorted(glob.glob(os.path.join(d, "*.jpg"))):
            img = cv2.imread(p)
            if img is None or min(img.shape[:2]) < MIN_SIDE:
                continue
            smalls.append(cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA))
        n = len(smalls)
        for k, s in enumerate(smalls):
            hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
            X.append(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
            y.append(label); person.append(pid); attack.append(cat); light.append(lt)
            pos.append(k / max(1, n))
            colour.append([s[:, :, 0].mean(), s[:, :, 1].mean(), s[:, :, 2].mean(),
                           hsv[:, :, 1].mean(), hsv[:, :, 2].mean()])
        print(f"  {cat:8s} {os.path.basename(d):8s} {lt:6s} {n} images")

if not X:
    raise SystemExit("No images found. Check that dataset2 exists.")
X = np.array(X, dtype=np.uint8); y = np.array(y); person = np.array(person)
attack = np.array(attack); light = np.array(light); pos = np.array(pos)
colour = np.array(colour, dtype=np.float32)
persons = sorted(set(person))
print(f"\nTotal {len(X)} images | persons: {persons}")
if len(persons) < 3:
    raise SystemExit("Need at least 3 persons for leave-one-person-out.")

# ---------------- AUGMENTATION (training only) ----------------
def augment(img):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), random.uniform(0.9, 1.1))
    M[:, 2] += (random.uniform(-0.08, 0.08) * w, random.uniform(-0.08, 0.08) * h)
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        out = cv2.flip(out, 1)
    out = out.astype(np.float32) * random.uniform(0.6, 1.4) + random.uniform(-20, 20)
    out = np.clip(out, 0, 255)
    out = 255.0 * (out / 255.0) ** random.uniform(0.7, 1.4)
    if BLUR_AUG and random.random() < 0.7:          # same for real AND attack images
        if random.random() < 0.5:
            s = random.uniform(0.3, 1.0)             # shrink then enlarge = lost detail
            small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))),
                               interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            out = cv2.GaussianBlur(out, (0, 0), random.uniform(0.5, 3.0))
    if random.random() < 0.5:
        out = out + np.random.normal(0, random.uniform(1, 8), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)

def finalize(img):
    x = img.astype(np.float32) / 255.0
    if NORM:
        x = (x - x.mean()) / (x.std() + 1e-3)
    return x

def prep_batch(arr):
    return np.stack([finalize(i) for i in arr])[..., None]

class Gen(Sequence):
    def __init__(self, Xd, yd, batch):
        self.Xd, self.yd, self.batch = Xd, yd, batch
        self.idx = np.arange(len(Xd))
        np.random.shuffle(self.idx)
    def __len__(self):
        return int(np.ceil(len(self.Xd) / self.batch))
    def __getitem__(self, i):
        ids = self.idx[i * self.batch:(i + 1) * self.batch]
        xb = np.stack([finalize(augment(self.Xd[j])) for j in ids])
        return xb[..., None], to_categorical(self.yd[ids], 2)
    def on_epoch_end(self):
        np.random.shuffle(self.idx)

# ---------------- MODEL ----------------
def build_model():
    def block(f, first=False):
        kw = {"input_shape": (IMG, IMG, 1)} if first else {}
        return [layers.Conv2D(f, (3, 3), activation="relu", padding="same", **kw),
                layers.BatchNormalization(), layers.MaxPooling2D((2, 2))]
    m = models.Sequential(
        block(32, True) + block(64) + block(128) + block(256) +
        [layers.Flatten(),
         layers.Dense(512, activation="relu"), layers.Dropout(0.5),
         layers.Dense(128, activation="relu"), layers.Dropout(0.3),
         layers.Dense(2, activation="softmax")])
    m.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return m

def train_model(tr_idx, va_idx):
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr_idx])
    model = build_model()
    hist = model.fit(
        Gen(X[tr_idx], y[tr_idx], BATCH), epochs=MAX_EPOCHS,
        validation_data=(prep_batch(X[va_idx]), to_categorical(y[va_idx], 2)),
        class_weight={0: float(w[0]), 1: float(w[1])}, verbose=2,
        callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                   ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6)])
    return model, hist

# ---------------- METRICS ----------------
def eer_of(yt, score):
    fpr, tpr, _ = roc_curve(yt, score)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[i] + fnr[i]) / 2)

def metrics(yt, score, att, lt):
    pred = (score >= 0.5).astype(int)
    real = yt == 0
    out = {"accuracy": float((pred == yt).mean()),
           "BPCER": float((pred[real] == 1).mean()),
           "APCER": float((pred[~real] == 0).mean()),
           "AUC": float(roc_auc_score(yt, score)),
           "EER": eer_of(yt, score)}
    out["ACER"] = (out["APCER"] + out["BPCER"]) / 2
    tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
    out["precision"] = float(tp / max(1, tp + fp))
    out["recall"] = 1.0 - out["APCER"]          # spoof detection rate
    for a in ("printed", "replay"):
        m = att == a
        if m.any():
            out[f"APCER_{a}"] = float((pred[m] == 0).mean())
    for l in ("day", "night"):
        mr, ms = real & (lt == l), (~real) & (lt == l)
        if mr.any(): out[f"BPCER_{l}"] = float((pred[mr] == 1).mean())
        if ms.any(): out[f"APCER_{l}"] = float((pred[ms] == 0).mean())
    return out

# ---------------- LEAVE-ONE-PERSON-OUT ----------------
folds = only if only else ([] if do_final else persons)
for tp in folds:
    if tp not in persons:
        print(f"Skipping {tp}: not found"); continue
    print(f"\n================ FOLD: test person = {tp}  (mode={mode}) ================")
    train_pool = person != tp
    tr_idx = np.where(train_pool & (pos < TRAIN_END))[0]
    va_idx = np.where(train_pool & (pos >= VAL_START))[0]
    te_idx = np.where(person == tp)[0]
    print(f"train={len(tr_idx)}  val={len(va_idx)}  test={len(te_idx)}")

    model, hist = train_model(tr_idx, va_idx)
    model.save(f"models/{PREFIX}_fold_{tp}.keras")
    score = model.predict(prep_batch(X[te_idx]), batch_size=128, verbose=0)[:, 1]
    cnn = metrics(y[te_idx], score, attack[te_idx], light[te_idx])

    pool = np.where(train_pool)[0]
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(colour[pool], y[pool])
    base = metrics(y[te_idx], rf.predict_proba(colour[te_idx])[:, 1], attack[te_idx], light[te_idx])

    res = {"test_person": tp, "mode": mode, "epochs_run": len(hist.history["loss"]),
           "cnn_gray": cnn, "colour_only_baseline": base}
    with open(f"results/{PREFIX}_fold_{tp}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{tp}] CNN(gray)  ACER={cnn['ACER']*100:.1f}%  APCER={cnn['APCER']*100:.1f}%  "
          f"BPCER={cnn['BPCER']*100:.1f}%  AUC={cnn['AUC']:.3f}")
    print(f"[{tp}] by light:  BPCER day={cnn.get('BPCER_day', float('nan'))*100:.1f}%  "
          f"night={cnn.get('BPCER_night', float('nan'))*100:.1f}%   "
          f"APCER day={cnn.get('APCER_day', float('nan'))*100:.1f}%  "
          f"night={cnn.get('APCER_night', float('nan'))*100:.1f}%")
    print(f"[{tp}] ColourOnly ACER={base['ACER']*100:.1f}%  AUC={base['AUC']:.3f}")

# ---------------- SUMMARY OF SAVED FOLDS (this mode) ----------------
files = sorted(glob.glob(f"results/{PREFIX}_fold_*.json"))
if files:
    allr = [json.load(open(f)) for f in files]
    keys = ["accuracy", "precision", "recall", "ACER", "APCER", "APCER_printed", "APCER_replay", "BPCER",
            "BPCER_day", "BPCER_night", "AUC", "EER"]
    print(f"\n============ SUMMARY (mode={mode}, held-out persons) ============")
    print(f"{'person':8s}" + "".join(f"{k:>14s}" for k in keys))
    rows = []
    for r in allr:
        c = r["cnn_gray"]
        print(f"{r['test_person']:8s}" + "".join(f"{c.get(k, float('nan')):14.3f}" for k in keys))
        rows.append([r["test_person"]] + [c.get(k, "") for k in keys])
    print("-" * 70)
    for name, field in (("CNN gray", "cnn_gray"), ("Colour only", "colour_only_baseline")):
        vals = {k: [r[field][k] for r in allr if k in r[field]] for k in keys}
        print(f"{name:12s}" + "  ".join(f"{k}={np.mean(v):.3f}+-{np.std(v):.3f}"
                                      for k, v in vals.items() if v))
    with open(f"results/{PREFIX}_summary.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["person"] + keys); wr.writerows(rows)
    print(f"\nSaved results/{PREFIX}_summary.csv")

# ---------------- FINAL MODEL ON ALL PERSONS ----------------
if do_final:
    print(f"\n================ FINAL MODEL (all persons, mode={mode}) ================")
    tr_idx = np.where(pos < TRAIN_END)[0]
    va_idx = np.where(pos >= VAL_START)[0]
    model, hist = train_model(tr_idx, va_idx)
    model.save(FINAL_OUT)
    print(f"Saved {FINAL_OUT}")
    print("Live preprocessing: BGR -> grayscale, cv2.resize((128,128), INTER_AREA), /255"
          + (", then (x - mean) / (std + 1e-3) per image" if NORM else "")
          + ", shape (1,128,128,1). Output: [P(real), P(spoof)].")