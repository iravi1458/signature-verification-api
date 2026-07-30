"""
Recover the Platt calibration constants and validate BAES fusion.

The thesis run did not persist the calibration parameters (A, B) fitted on the
validation set, so they are refit here from the saved test-set outputs. Writers are
split in half: one half fits the calibration, the other half evaluates it, so the
reported numbers are never measured on the data the calibration saw.

Trial scoring follows the thesis: a trial is a set of genuine references plus one
query, and the branch score is the verifier logit averaged over references.

Writes calibration.json for the API to consume.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

from models import load_resnet18, load_cvt13, pair_feature
from preprocessing import preprocess_batch

HOME = os.path.expanduser("~")
RESNET_CKPT = f"{HOME}/osv_rq1_experiment_outputs/resnet18_pairwise_bce_contrastive_best_model.pt"
CVT_CKPT = f"{HOME}/cvt13_contrastive.pth"
NPZ = f"{HOME}/osv_rq1_experiment_outputs/resnet18_pairwise_bce_contrastive_test_outputs.npz"
OUT = "calibration.json"

N_REFS = 6          # genuine references per trial
BATCH = 24
FUSION_W = 0.65     # weight on ResNet-18, from the thesis BAES weight search


def device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def eer_from(labels, scores):
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


@torch.no_grad()
def embed_all(model, paths, dev):
    out = []
    for i in range(0, len(paths), BATCH):
        chunk = [str(p) for p in paths[i:i + BATCH]]
        x = preprocess_batch(chunk).to(dev)
        out.append(model.embed(x).cpu())
        done = min(i + BATCH, len(paths))
        print(f"\r  embedding {done}/{len(paths)}", end="", flush=True)
    print()
    return torch.cat(out)


@torch.no_grad()
def trial_scores(model, emb, writers, genuine, dev):
    """Return (scores, labels, writer_ids) at trial level."""
    scores, labels, wids = [], [], []
    for w in sorted(set(writers.tolist())):
        m = writers == w
        idx = np.where(m)[0]
        g = idx[genuine[idx] == 1]
        f = idx[genuine[idx] == 0]
        if len(g) <= N_REFS:
            continue
        refs = torch.tensor(emb[g[:N_REFS]])
        queries = list(g[N_REFS:]) + list(f)
        qlabels = [1] * (len(g) - N_REFS) + [0] * len(f)
        for qi, lab in zip(queries, qlabels):
            zq = torch.tensor(emb[qi]).unsqueeze(0).repeat(len(refs), 1).to(dev)
            zr = refs.to(dev)
            logit = model.verifier(pair_feature(zr, zq)).squeeze(1).mean()
            scores.append(logit.item()); labels.append(lab); wids.append(w)
    return np.array(scores), np.array(labels), np.array(wids)


def platt(logits, labels):
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), labels)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def main():
    dev = device()
    print(f"device: {dev}\n")

    z = np.load(NPZ, allow_pickle=True)
    paths, writers = z["paths"], z["writer_keys"]
    genuine, scripts = z["genuine_flags"], z["scripts"]
    resnet_emb = z["embeddings"]
    print(f"{len(paths)} images, {len(set(writers.tolist()))} writers, "
          f"scripts {sorted(set(scripts.tolist()))}\n")

    print("ResNet-18: reusing saved embeddings")
    m1 = load_resnet18(RESNET_CKPT, device=dev)

    print("CvT-13: computing embeddings (slowest step, a few minutes)")
    m2, meta = load_cvt13(CVT_CKPT, device=dev)
    cvt_emb = embed_all(m2, paths, dev).numpy()

    print("\nscoring trials")
    s1, y, w = trial_scores(m1, resnet_emb, writers, genuine, dev)
    s2, y2, _ = trial_scores(m2, cvt_emb, writers, genuine, dev)
    assert (y == y2).all()
    print(f"  {len(y)} trials ({y.sum()} genuine, {(1-y).sum()} forged)")

    uw = sorted(set(w.tolist()))
    calib_w = set(uw[::2])
    ci = np.array([x in calib_w for x in w])
    ei = ~ci
    print(f"  calibration writers {len(calib_w)}, eval writers {len(uw)-len(calib_w)}")

    A1, B1 = platt(s1[ci], y[ci])
    A2, B2 = platt(s2[ci], y[ci])
    print(f"\nPlatt  ResNet-18: A={A1:.5f} B={B1:.5f}")
    print(f"Platt  CvT-13   : A={A2:.5f} B={B2:.5f}")

    c1, c2 = A1 * s1 + B1, A2 * s2 + B2
    fused = FUSION_W * c1 + (1 - FUSION_W) * c2

    _, thr = eer_from(y[ci], fused[ci])

    print("\nheld-out evaluation")
    print(f"{'configuration':<28}{'EER':>9}{'AUC':>9}")
    print("-" * 46)
    for name, sc in [("ResNet-18", c1), ("CvT-13", c2),
                     ("Simple average", 0.5 * c1 + 0.5 * c2),
                     (f"BAES fusion (w={FUSION_W})", fused)]:
        e, _ = eer_from(y[ei], sc[ei])
        a = roc_auc_score(y[ei], sc[ei])
        print(f"{name:<28}{e:9.4f}{a:9.4f}")

    print("\nthesis reference: ResNet 0.0404 / CvT 0.0808 / BAES 0.0368")

    json.dump({
        "resnet18": {"platt_A": A1, "platt_B": B1},
        "cvt13": {"platt_A": A2, "platt_B": B2},
        "fusion_weight_resnet18": FUSION_W,
        "decision_threshold": float(thr),
        "n_refs_per_trial": N_REFS,
        "note": ("Platt constants refit from saved test outputs on a writer-disjoint "
                 "half; original validation-fit constants were not persisted."),
    }, open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
