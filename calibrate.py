"""
Regenerate calibration.json from the thesis validation scores.

Fits a Platt calibration for each branch on the deduplicated Hindi and Bengali
validation trials of the seed-42 pair (the configuration reported in Chapter 4 of the thesis), applies the
fusion weight selected on validation (w = 0.65 on ResNet-18), and takes the decision
threshold at the equal-error point of the fused validation scores. Test trials are used
only to report the resulting error rates; nothing is fitted on them.

Inputs are the thesis prediction files (one row per trial, 12 references per trial):

    resnet_predictions_seed42.csv   cvt_predictions.csv

with columns split, trial_id, label and a logit column. Set SCORES_DIR to their folder.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

SCORES_DIR = os.environ.get("SCORES_DIR", os.path.expanduser("~/clean_scores"))
RESNET_SCORES = "resnet_predictions_seed42.csv"
CVT_SCORES = "cvt_predictions.csv"
FUSION_W = 0.65
OUT = "calibration.json"


def load(name: str, col: str) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(SCORES_DIR, name))
    logit = next(c for c in d.columns if "logit" in c.lower())
    d = d[d.script.str.lower() != "english"]   # CEDAR excluded: scan background decides genuine vs forged
    return d[["split", "trial_id", "label", logit]].rename(columns={logit: col})


def eer_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float(fpr[i]), float(thr[i])


def main() -> None:
    d = load(RESNET_SCORES, "R").merge(load(CVT_SCORES, "C")[["split", "trial_id", "C"]],
                                       on=["split", "trial_id"])
    val, test = d[d.split == "val"], d[d.split == "test"]

    platt = {}
    for b in ("R", "C"):
        lr = LogisticRegression(C=1e6, solver="lbfgs").fit(val[[b]].values, val.label.values)
        platt[b] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    def fuse(x):
        return (FUSION_W * (platt["R"][0] * x.R + platt["R"][1])
                + (1 - FUSION_W) * (platt["C"][0] * x.C + platt["C"][1])).values

    _, threshold = eer_threshold(val.label.values, fuse(val))

    y, s = test.label.values, fuse(test)
    accept = s >= threshold
    print(f"validation trials {len(val)}, test trials {len(test)}")
    print(f"test: EER {eer_threshold(y, s)[0]:.4f}, AUC {roc_auc_score(y, s):.4f}, "
          f"FAR {accept[y == 0].mean():.4f}, FRR {(~accept[y == 1]).mean():.4f} at the validation threshold")

    cal = {
        "resnet18": {"platt_A": platt["R"][0], "platt_B": platt["R"][1]},
        "cvt13": {"platt_A": platt["C"][0], "platt_B": platt["C"][1]},
        "fusion_weight_resnet18": FUSION_W,
        "decision_threshold": threshold,
        "n_refs_per_trial": 12,
        "note": (f"Chapter 4 configuration: Platt constants and threshold fitted on the {len(val)} deduplicated "
                 "Hindi and Bengali validation trials of the seed-42 pair (resnet18_contrastive_seed42.pt, cvt13_contrastive.pth); "
                 "fusion weight selected on validation."),
    }
    with open(OUT, "w") as fh:
        json.dump(cal, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
