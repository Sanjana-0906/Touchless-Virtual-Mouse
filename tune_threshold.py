"""
tune_threshold.py  -  choose the decision threshold from the held-out predictions
(no retraining, no dataset needed, takes 1 second).

Run from the project folder AFTER make_final_results.py:
    python tune_threshold.py

It reads final_results/predictions.csv (P(spoof) of every image from a model that never saw that
person) and shows, for each threshold, how many real hands are wrongly rejected (BPCER) and how many
attacks wrongly get in (APCER). A HIGHER threshold = fewer real hands rejected, a few more attacks accepted.

Then set the number you choose in config.py :   CNN_SPOOF_THRESHOLD = 0.xx
"""
import os
import numpy as np
import pandas as pd

f = os.path.join("final_results", "predictions.csv")
d = pd.read_csv(f)
y, s = d["true_label"].values, d["p_spoof"].values
real, spoof = y == 0, y == 1
day = (d["light"] == "day").values
persons = sorted(d["person"].unique())


def rates(thr):
    pred = s >= thr
    apcer = float((~pred[spoof]).mean())
    bpcer = float(pred[real].mean())
    return {"thr": thr, "accuracy": float((pred == (y == 1)).mean()), "APCER": apcer, "BPCER": bpcer,
            "ACER": (apcer + bpcer) / 2,
            "BPCER_day": float(pred[real & day].mean()), "BPCER_night": float(pred[real & ~day].mean()),
            "APCER_printed": float((~pred[(d["attack_type"] == "printed").values]).mean()),
            "APCER_replay": float((~pred[(d["attack_type"] == "replay").values]).mean()),
            "worst_person_BPCER": max(float(pred[real & (d["person"] == p).values].mean()) for p in persons)}


T = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
R = pd.DataFrame([rates(t) for t in T])
pd.set_option("display.width", 200)
out = R.copy()
for c in out.columns[1:]:
    out[c] = (out[c] * 100).round(1).astype(str) + "%"
print("\nHELD-OUT RESULTS AT EACH THRESHOLD (this is the per-image score, before the live 7-frame smoothing)\n")
print(out.to_string(index=False))

ok = R[R["APCER"] <= 0.05]
best = ok.loc[ok["BPCER"].idxmin()] if len(ok) else R.loc[R["ACER"].idxmin()]
print(f"\nSUGGESTED: threshold {best['thr']:.2f}  ->  APCER {best['APCER']*100:.1f}% , BPCER {best['BPCER']*100:.1f}% "
      f"(daylight real-hand rejection {best['BPCER_day']*100:.1f}%)")
print("(rule used: the lowest real-hand rejection that still keeps attacks accepted at 5% or less)")
print("\nTo use it:  open config.py and change   CNN_SPOOF_THRESHOLD = 0.5   to   CNN_SPOOF_THRESHOLD = "
      f"{best['thr']:.2f}")
print("\nFor the paper: keep reporting the 0.5 results as the main numbers and say the operating point was "
      "raised afterwards for the live demo (it was chosen on the same held-out data, so do not present the new "
      "numbers as a fresh test).")
R.to_csv(os.path.join("final_results", "threshold_sweep.csv"), index=False)
print("saved final_results/threshold_sweep.csv")