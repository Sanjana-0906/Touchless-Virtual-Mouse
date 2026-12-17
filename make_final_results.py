"""
make_final_results.py  -  one script that produces EVERY number and figure for the paper
for the deployed spoof detector (texture features + Random Forest).

Run from the project folder (needs the dataset2 folder, same as train_feature_model.py):
    python make_final_results.py
    python make_final_results.py --root dataset2 --trees 300
    python make_final_results.py --skip_learning        # faster (skips the learning-curve part)

Everything is saved into the folder  final_results/ :

  NUMBERS
    metrics_summary.txt          <- paper-ready table (accuracy, precision, recall, F1, ...)
    metrics_summary.csv
    per_person_metrics.csv       <- each held-out person on his/her own
    breakdown.csv                <- day vs night, printed vs replay
    comparison_table.csv         <- deployed model vs colour-only baseline
    classification_report.txt
    predictions.csv              <- P(spoof) for every image from the held-out model
    training_curve_data.csv, learning_curve_data.csv, feature_importance.csv, run_info.json
  FIGURES (300 dpi)
    confusion_matrix.png   roc_curve.png   precision_recall_curve.png
    training_curves.png    (loss + accuracy vs number of trees, train vs held-out person)
    learning_curve.png     (accuracy vs amount of training data)
    per_person_metrics.png error_breakdown.png   score_distribution.png   feature_importance.png

HOW THE NUMBERS ARE OBTAINED (write this in the paper)
  Leave-one-person-out (LOPO): for each of the persons, a model is trained on all the OTHER persons
  and tested on the person it has never seen. All test predictions are pooled for the overall
  numbers; the per-person numbers show the spread. Positive class = SPOOF, threshold 0.5.

NOTE: a Random Forest has no "epochs". The equivalent of an epoch is "number of trees":
  training_curves.png shows loss/accuracy as trees are added.
"""
import os
import sys
import glob
import json
import time
import argparse
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, matthews_corrcoef, log_loss,
                             classification_report)

from modules.spoof_features import features, cols, NAMES, PRESETS, IMG

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="dataset2")
ap.add_argument("--out", default="final_results")
ap.add_argument("--trees", type=int, default=300)
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--max_per_folder", type=int, default=0, help="0 = use all images (use e.g. 50 for a quick test)")
ap.add_argument("--skip_learning", action="store_true")
args = ap.parse_args()

SEED, MIN_SIDE, THR = 42, 48, args.threshold
OUT = args.out
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, RED, GREY, GREEN = "#1768C7", "#E0393E", "#667085", "#16A673"


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=300)
    plt.close()
    print("  saved", name)


# =====================================================================  load dataset2 + features
SOURCES = [("real", os.path.join(args.root, "real"), 0),
           ("printed", os.path.join(args.root, "spoof", "printed"), 1),
           ("replay", os.path.join(args.root, "spoof", "replay"), 1)]
F, y, person, attack, light, session = [], [], [], [], [], []
t0 = time.time()
print("Computing features (this is the slow part, a few minutes) ...")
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
        n = 0
        for p in files:
            img = cv2.imread(p)
            if img is None or min(img.shape[:2]) < MIN_SIDE:
                continue
            s = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
            F.append(features(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), s))
            y.append(label); person.append(pid); attack.append(cat); light.append(lt)
            session.append(os.path.basename(d))
            n += 1
        print(f"  {cat:8s} {os.path.basename(d):8s} {lt:6s} {n}")
if not F:
    sys.exit(f"No images found under {args.root}/ (expected real/, spoof/printed/, spoof/replay/ with *_sNN folders)")
F, y = np.array(F), np.array(y)
person, attack, light, session = map(np.array, (person, attack, light, session))
persons = sorted(set(person.tolist()))
print(f"\n{len(F)} images from {len(persons)} persons {persons} "
      f"(real {int((y == 0).sum())}, spoof {int((y == 1).sum())}); features took {time.time() - t0:.0f}s")

C_TEXT = cols(PRESETS["texture"])          # the feature set used by the app
C_COL = cols(["colour"])                   # baseline


# =====================================================================  metrics
def eer_of(yt, s):
    fpr, tpr, _ = roc_curve(yt, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + (1 - tpr)[i]) / 2)


def all_metrics(yt, s, thr=THR):
    """Positive class = SPOOF."""
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else float("nan")
    m = {
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "precision": div(tp, tp + fp),                 # of images called SPOOF, how many really were
        "recall": div(tp, tp + fn),                    # of real attacks, how many were caught (= 1 - APCER)
        "specificity": div(tn, tn + fp),               # of real hands, how many were accepted (= 1 - BPCER)
        "APCER": div(fn, fn + tp),                     # attack accepted as real
        "BPCER": div(fp, fp + tn),                     # real hand rejected
    }
    m["F1"] = div(2 * m["precision"] * m["recall"], m["precision"] + m["recall"]) \
        if m["precision"] == m["precision"] and m["recall"] == m["recall"] else float("nan")
    m["ACER"] = (m["APCER"] + m["BPCER"]) / 2
    m["balanced_accuracy"] = (m["recall"] + m["specificity"]) / 2
    m["MCC"] = float(matthews_corrcoef(yt, pred)) if len(set(pred)) > 1 else 0.0
    m["AUC"] = float(roc_auc_score(yt, s)) if len(set(yt)) > 1 else float("nan")
    m["AP"] = float(average_precision_score(yt, s)) if len(set(yt)) > 1 else float("nan")
    m["EER"] = eer_of(yt, s) if len(set(yt)) > 1 else float("nan")
    m["log_loss"] = float(log_loss(yt, np.clip(s, 1e-6, 1 - 1e-6), labels=[0, 1]))
    m["tn"], m["fp"], m["fn"], m["tp"] = int(tn), int(fp), int(fn), int(tp)
    return m


def make_rf(trees):
    return RandomForestClassifier(trees, random_state=SEED, n_jobs=-1, min_samples_leaf=2, class_weight="balanced")


def tree_curve(rf, X, yt, checkpoints):
    """loss / accuracy of the forest when only the first k trees are used."""
    X = X.astype(np.float32)
    probs = np.stack([t.predict_proba(X)[:, 1] for t in rf.estimators_])      # trees x samples
    cum = np.cumsum(probs, axis=0) / np.arange(1, len(probs) + 1)[:, None]
    loss, acc = [], []
    for k in checkpoints:
        p = cum[k - 1]
        loss.append(log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        acc.append(float(((p >= THR).astype(int) == yt).mean()))
    return np.array(loss), np.array(acc)


# =====================================================================  leave-one-person-out
checkpoints = sorted(set([k for k in (1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500) if k <= args.trees]
                         + [args.trees]))
oof = np.zeros(len(y))                       # held-out P(spoof), texture model
oof_col = np.zeros(len(y))                   # held-out P(spoof), colour baseline
tc = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
per_person = {}
print("\nLeave-one-person-out training ...")
for tp_ in persons:
    tr, te = np.where(person != tp_)[0], np.where(person == tp_)[0]
    rf = make_rf(args.trees).fit(F[tr][:, C_TEXT], y[tr])
    oof[te] = rf.predict_proba(F[te][:, C_TEXT])[:, 1]
    rfc = make_rf(args.trees).fit(F[tr][:, C_COL], y[tr])
    oof_col[te] = rfc.predict_proba(F[te][:, C_COL])[:, 1]
    a, b = tree_curve(rf, F[tr][:, C_TEXT], y[tr], checkpoints)
    c, d = tree_curve(rf, F[te][:, C_TEXT], y[te], checkpoints)
    tc["train_loss"].append(a); tc["train_acc"].append(b); tc["test_loss"].append(c); tc["test_acc"].append(d)
    per_person[tp_] = all_metrics(y[te], oof[te])
    m = per_person[tp_]
    print(f"  held-out {tp_}: train {len(tr)} / test {len(te)}   acc {m['accuracy']*100:5.1f}%  "
          f"APCER {m['APCER']*100:5.1f}%  BPCER {m['BPCER']*100:5.1f}%  ACER {m['ACER']*100:5.1f}%")

overall = all_metrics(y, oof)
overall_col = all_metrics(y, oof_col)
KEYS = ["accuracy", "precision", "recall", "F1", "specificity", "balanced_accuracy", "APCER", "BPCER", "ACER",
        "EER", "AUC", "AP", "MCC", "log_loss"]
mean_pp = {k: float(np.nanmean([per_person[p][k] for p in persons])) for k in KEYS}
std_pp = {k: float(np.nanstd([per_person[p][k] for p in persons])) for k in KEYS}

# ---------------------------------------------------------------- tables
rows = [{"metric": k, "pooled_all_held_out_images": overall[k], "mean_over_persons": mean_pp[k],
         "std_over_persons": std_pp[k]} for k in KEYS]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics_summary.csv"), index=False)

pp = pd.DataFrame([{"person": p, "n_images": int((person == p).sum()), **{k: per_person[p][k] for k in KEYS}}
                   for p in persons])
pp.to_csv(os.path.join(OUT, "per_person_metrics.csv"), index=False)

brk = []
real = y == 0
for l in ("day", "night"):
    m = real & (light == l)
    if m.any():
        brk.append({"group": f"real hands, {l} light", "n": int(m.sum()),
                    "error_rate": float(((oof[m] >= THR)).mean()), "error_meaning": "BPCER (real hand rejected)"})
for a in ("printed", "replay"):
    m = attack == a
    if m.any():
        brk.append({"group": f"{a} attack", "n": int(m.sum()),
                    "error_rate": float(((oof[m] < THR)).mean()), "error_meaning": "APCER (attack accepted)"})
for a in ("printed", "replay"):
    for l in ("day", "night"):
        m = (attack == a) & (light == l)
        if m.any():
            brk.append({"group": f"{a} attack, {l} light", "n": int(m.sum()),
                        "error_rate": float(((oof[m] < THR)).mean()), "error_meaning": "APCER (attack accepted)"})
brk = pd.DataFrame(brk)
brk.to_csv(os.path.join(OUT, "breakdown.csv"), index=False)

cmp_rows = []
for name, m in (("Colour-only baseline", overall_col), ("Texture features (deployed)", overall)):
    cmp_rows.append({"model": name, **{k: m[k] for k in ["accuracy", "precision", "recall", "F1", "APCER", "BPCER",
                                                          "ACER", "EER", "AUC"]}})
pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT, "comparison_table.csv"), index=False)

pd.DataFrame({"person": person, "session": session, "attack_type": attack, "light": light, "true_label": y,
              "p_spoof": oof, "predicted": (oof >= THR).astype(int)}).to_csv(
    os.path.join(OUT, "predictions.csv"), index=False)

with open(os.path.join(OUT, "classification_report.txt"), "w") as fh:
    fh.write("Leave-one-person-out, pooled over all held-out images (threshold %.2f)\n\n" % THR)
    fh.write(classification_report(y, (oof >= THR).astype(int), target_names=["REAL", "SPOOF"], digits=4))

pct = lambda v: f"{v*100:6.2f}%"
lines = []
lines.append("=" * 88)
lines.append("SPOOF DETECTOR - FINAL RESULTS  (texture features + Random Forest, leave-one-person-out)")
lines.append("=" * 88)
lines.append(f"Images: {len(y)}  (real {int((y==0).sum())}, spoof {int((y==1).sum())})   persons: {', '.join(persons)}")
lines.append(f"Trees: {args.trees}   threshold: {THR}   positive class: SPOOF\n")
lines.append(f"{'metric':22s}{'pooled (all images)':>22s}{'mean over persons':>22s}")
for k in KEYS:
    if k in ("AUC", "AP", "MCC"):
        lines.append(f"{k:22s}{overall[k]:22.4f}{mean_pp[k]:15.4f} +- {std_pp[k]:.4f}")
    elif k == "log_loss":
        lines.append(f"{'loss (log-loss)':22s}{overall[k]:22.4f}{mean_pp[k]:15.4f} +- {std_pp[k]:.4f}")
    else:
        lines.append(f"{k:22s}{pct(overall[k]):>22s}{pct(mean_pp[k]):>15s} +- {std_pp[k]*100:.2f}%")
lines.append("\nConfusion matrix (pooled)   rows = actual, columns = predicted")
lines.append(f"                 REAL     SPOOF\n  REAL      {overall['tn']:8d}  {overall['fp']:8d}\n  SPOOF     {overall['fn']:8d}  {overall['tp']:8d}")
lines.append("\nPER PERSON (each person is unseen by the model that tests them)")
lines.append(f"{'person':8s}{'accuracy':>10s}{'precision':>11s}{'recall':>9s}{'F1':>9s}{'APCER':>9s}{'BPCER':>9s}{'ACER':>9s}")
for p in persons:
    m = per_person[p]
    lines.append(f"{p:8s}{pct(m['accuracy']):>10s}{pct(m['precision']):>11s}{pct(m['recall']):>9s}{pct(m['F1']):>9s}"
                 f"{pct(m['APCER']):>9s}{pct(m['BPCER']):>9s}{pct(m['ACER']):>9s}")
lines.append("\nERROR BREAKDOWN")
for _, r in brk.iterrows():
    lines.append(f"  {r['group']:34s} n={r['n']:6d}   error {pct(r['error_rate'])}   ({r['error_meaning']})")
lines.append("\nCOMPARISON")
lines.append(f"{'model':30s}{'accuracy':>10s}{'precision':>11s}{'recall':>9s}{'F1':>9s}{'ACER':>9s}{'EER':>9s}")
for r in cmp_rows:
    lines.append(f"{r['model']:30s}{pct(r['accuracy']):>10s}{pct(r['precision']):>11s}{pct(r['recall']):>9s}"
                 f"{pct(r['F1']):>9s}{pct(r['ACER']):>9s}{pct(r['EER']):>9s}")
lines.append("\nGLOSSARY: APCER = attacks accepted as real (dangerous). BPCER = real hands rejected. "
             "ACER = (APCER+BPCER)/2. recall = 1-APCER, specificity = 1-BPCER.")
txt = "\n".join(lines)
open(os.path.join(OUT, "metrics_summary.txt"), "w", encoding="utf-8").write(txt)
print("\n" + txt + "\n")

# =====================================================================  figures
print("Drawing figures ...")

# 1 confusion matrix
cm = np.array([[overall["tn"], overall["fp"]], [overall["fn"], overall["tp"]]])
fig, ax = plt.subplots(figsize=(5, 4.3))
ax.grid(False)
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum() * 100:.1f}%)", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1], ["REAL", "SPOOF"]); ax.set_yticks([0, 1], ["REAL", "SPOOF"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion matrix (leave-one-person-out)\naccuracy {overall['accuracy']*100:.1f}%")
save_fig("confusion_matrix.png")

# 2 ROC
plt.figure(figsize=(5.2, 4.6))
for p in persons:
    te = person == p
    f_, t_, _ = roc_curve(y[te], oof[te])
    plt.plot(f_, t_, lw=1, alpha=0.7, label=f"{p} (AUC {per_person[p]['AUC']:.3f})")
f_, t_, _ = roc_curve(y, oof)
plt.plot(f_, t_, color=BLUE, lw=2.5, label=f"all (AUC {overall['AUC']:.3f})")
f_, t_, _ = roc_curve(y, oof_col)
plt.plot(f_, t_, color=GREY, lw=1.8, ls="--", label=f"colour-only baseline ({overall_col['AUC']:.3f})")
plt.plot([0, 1], [0, 1], color="#bbb", lw=1)
plt.xlabel("False positive rate  (= BPCER)"); plt.ylabel("True positive rate  (= 1 - APCER)")
plt.title("ROC curve"); plt.legend(loc="lower right", fontsize=8)
save_fig("roc_curve.png")

# 3 precision-recall
plt.figure(figsize=(5.2, 4.6))
pr, rc, _ = precision_recall_curve(y, oof)
plt.plot(rc, pr, color=BLUE, lw=2.5, label=f"texture (AP {overall['AP']:.3f})")
pr, rc, _ = precision_recall_curve(y, oof_col)
plt.plot(rc, pr, color=GREY, lw=1.8, ls="--", label=f"colour-only (AP {overall_col['AP']:.3f})")
plt.xlabel("Recall (attacks caught)"); plt.ylabel("Precision"); plt.title("Precision-recall curve")
plt.ylim(0, 1.02); plt.legend(loc="lower left")
save_fig("precision_recall_curve.png")

# 4 training curves (loss + accuracy vs number of trees)
arr = {k: np.array(v) for k, v in tc.items()}
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, ylab in ((axs[0], "loss", "Loss (log-loss)"), (axs[1], "acc", "Accuracy")):
    for kind, col, lab in (("train", BLUE, "training (seen persons)"), ("test", RED, "held-out person")):
        a = arr[f"{kind}_{key}"]
        mu, sd = a.mean(0), a.std(0)
        if key == "acc":
            mu, sd = mu * 100, sd * 100
        ax.plot(checkpoints, mu, color=col, lw=2, label=lab)
        ax.fill_between(checkpoints, mu - sd, mu + sd, color=col, alpha=0.15)
    ax.set_xlabel("Number of trees (training progress)"); ax.set_ylabel(ylab + (" (%)" if key == "acc" else ""))
    ax.set_xscale("log"); ax.legend()
axs[0].set_title("Loss vs trees"); axs[1].set_title("Accuracy vs trees")
axs[0].set_ylim(bottom=0)
fig.suptitle("Training curves (mean +- std over the leave-one-person-out folds)")
plt.tight_layout(rect=(0, 0, 1, 0.94))
plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=300)
plt.close()
print("  saved training_curves.png")
pd.DataFrame({"trees": checkpoints, "train_loss": arr["train_loss"].mean(0), "heldout_loss": arr["test_loss"].mean(0),
              "train_accuracy": arr["train_acc"].mean(0), "heldout_accuracy": arr["test_acc"].mean(0)}).to_csv(
    os.path.join(OUT, "training_curve_data.csv"), index=False)

# 5 learning curve (accuracy vs amount of training data)
if not args.skip_learning:
    print("Learning curve ...")
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    rng = np.random.RandomState(SEED)
    lc = {f: {"train": [], "test": [], "acer": []} for f in fracs}
    for tp_ in persons:
        tr, te = np.where(person != tp_)[0], np.where(person == tp_)[0]
        for f in fracs:
            sub = rng.choice(tr, max(50, int(len(tr) * f)), replace=False)
            if len(set(y[sub])) < 2:
                continue
            rf = make_rf(min(100, args.trees)).fit(F[sub][:, C_TEXT], y[sub])
            pt = rf.predict_proba(F[te][:, C_TEXT])[:, 1]
            ptr = rf.predict_proba(F[sub][:, C_TEXT])[:, 1]
            lc[f]["test"].append(((pt >= THR).astype(int) == y[te]).mean())
            lc[f]["train"].append(((ptr >= THR).astype(int) == y[sub]).mean())
            lc[f]["acer"].append(all_metrics(y[te], pt)["ACER"])
    xs = [f * 100 for f in fracs]
    plt.figure(figsize=(5.6, 4.2))
    for k, col, lab in (("train", BLUE, "training accuracy"), ("test", RED, "held-out person accuracy")):
        mu = np.array([np.mean(lc[f][k]) * 100 for f in fracs]); sd = np.array([np.std(lc[f][k]) * 100 for f in fracs])
        plt.plot(xs, mu, "o-", color=col, label=lab); plt.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.15)
    plt.xlabel("Training data used (%)"); plt.ylabel("Accuracy (%)"); plt.title("Learning curve")
    plt.legend(loc="lower right")
    save_fig("learning_curve.png")
    pd.DataFrame({"training_data_percent": xs,
                  "train_accuracy": [np.mean(lc[f]["train"]) for f in fracs],
                  "heldout_accuracy": [np.mean(lc[f]["test"]) for f in fracs],
                  "heldout_ACER": [np.mean(lc[f]["acer"]) for f in fracs]}).to_csv(
        os.path.join(OUT, "learning_curve_data.csv"), index=False)

# 6 per-person bars
fig, ax = plt.subplots(figsize=(7.5, 4.2))
w = 0.2
x = np.arange(len(persons))
for i, (k, col) in enumerate((("accuracy", BLUE), ("F1", GREEN), ("APCER", RED), ("BPCER", "#E6A100"))):
    v = [per_person[p][k] * 100 for p in persons]
    ax.bar(x + (i - 1.5) * w, v, w, label=k, color=col)
    for xi, vi in zip(x + (i - 1.5) * w, v):
        ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=7)
ax.set_xticks(x, persons); ax.set_ylabel("%"); ax.set_ylim(0, 108)
ax.set_title("Per-person results (each person unseen during training)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False)
save_fig("per_person_metrics.png")

# 7 error breakdown
b = brk[brk["group"].str.contains("real hands|attack$")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
cols_ = [("#E6A100" if "real" in g else RED) for g in b["group"]]
ax.barh(b["group"], b["error_rate"] * 100, color=cols_)
for i, v in enumerate(b["error_rate"] * 100):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Error rate (%)"); ax.set_title("Where the errors are (orange = real hand rejected, red = attack accepted)")
ax.invert_yaxis(); ax.set_xlim(0, max(10, b["error_rate"].max() * 100 * 1.25))
save_fig("error_breakdown.png")

# 8 score distribution
plt.figure(figsize=(6.2, 4))
bins = np.linspace(0, 1, 41)
plt.hist(oof[y == 0], bins, alpha=0.65, color=GREEN, label="real hands")
plt.hist(oof[y == 1], bins, alpha=0.65, color=RED, label="spoof (printed + replay)")
plt.axvline(THR, color="k", ls="--", lw=1.2, label=f"threshold {THR}")
plt.xlabel("P(spoof) from the held-out model"); plt.ylabel("Images"); plt.yscale("log")
plt.title("Score distribution"); plt.legend()
save_fig("score_distribution.png")

# 9 feature importance (final model trained on everyone, as deployed)
print("Final model for feature importance ...")
rf_all = make_rf(args.trees).fit(F[:, C_TEXT], y)
imp = rf_all.feature_importances_
order = np.argsort(imp)[::-1]
pd.DataFrame({"feature": [NAMES[C_TEXT[i]] for i in order], "importance": imp[order]}).to_csv(
    os.path.join(OUT, "feature_importance.csv"), index=False)
top = order[:15][::-1]
plt.figure(figsize=(6.2, 5))
plt.barh([NAMES[C_TEXT[i]] for i in top], imp[top], color=BLUE)
plt.xlabel("importance"); plt.title("Which cues separate real from spoof")
save_fig("feature_importance.png")

json.dump({"images": int(len(y)), "real": int((y == 0).sum()), "spoof": int((y == 1).sum()), "persons": persons,
           "trees": args.trees, "threshold": THR, "protocol": "leave-one-person-out", "seed": SEED,
           "feature_groups": PRESETS["texture"], "n_features": int(len(C_TEXT)),
           "pooled": {k: overall[k] for k in KEYS}},
          open(os.path.join(OUT, "run_info.json"), "w"), indent=2)
print(f"\nDONE. Everything is in the folder: {os.path.abspath(OUT)}")