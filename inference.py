"""
Ensemble inference for offline signature verification.

Loads both trained branches, scores a reference/query pair, calibrates each branch
into a common log-odds space, and fuses them with the thesis fusion weight.

    fused = w * platt(resnet18_logit) + (1 - w) * platt(cvt13_logit)

Decision is taken at the threshold recovered on held-out writers.
"""

from __future__ import annotations

import json
import math
import os
import time

import torch

from models import load_resnet18, load_cvt13, pair_feature
from preprocessing import preprocess_batch

HOME = os.path.expanduser("~")

RESNET_CKPT = os.environ.get(
    "RESNET_CKPT",
    f"{HOME}/osv_rq1_experiment_outputs/resnet18_pairwise_bce_contrastive_best_model.pt")
CVT_CKPT = os.environ.get("CVT_CKPT", f"{HOME}/cvt13_contrastive.pth")
CALIBRATION = os.environ.get("CALIBRATION", "calibration.json")


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class SignatureEnsemble:
    """Bias-aware CNN-Transformer ensemble verifier."""

    def __init__(self, device: str | None = None):
        self.device = pick_device(device)

        with open(CALIBRATION) as fh:
            cal = json.load(fh)
        self.A1 = cal["resnet18"]["platt_A"]
        self.B1 = cal["resnet18"]["platt_B"]
        self.A2 = cal["cvt13"]["platt_A"]
        self.B2 = cal["cvt13"]["platt_B"]
        self.w = cal["fusion_weight_resnet18"]
        self.threshold = cal["decision_threshold"]

        self.resnet = load_resnet18(RESNET_CKPT, device=self.device)
        self.cvt, self.cvt_meta = load_cvt13(CVT_CKPT, device=self.device)

    @torch.no_grad()
    def _branch_logit(self, model, refs: torch.Tensor, query: torch.Tensor) -> float:
        """Trial-level score: verifier logit averaged over all references."""
        zr = model.embed(refs)
        zq = model.embed(query).repeat(zr.shape[0], 1)
        return model.verifier(pair_feature(zr, zq)).squeeze(1).mean().item()

    @torch.no_grad()
    def verify(self, references: list, query) -> dict:
        """references: list of image paths/bytes. query: one image path/bytes."""
        t0 = time.perf_counter()

        xr = preprocess_batch(references).to(self.device)
        xq = preprocess_batch([query]).to(self.device)

        l1 = self._branch_logit(self.resnet, xr, xq)
        l2 = self._branch_logit(self.cvt, xr, xq)

        c1 = self.A1 * l1 + self.B1
        c2 = self.A2 * l2 + self.B2
        fused = self.w * c1 + (1 - self.w) * c2

        genuine = fused >= self.threshold
        elapsed = (time.perf_counter() - t0) * 1000

        return {
            "decision": "genuine" if genuine else "forged",
            "probability": round(sigmoid(fused), 4),
            "fused_score": round(fused, 4),
            "threshold": round(self.threshold, 4),
            "margin": round(fused - self.threshold, 4),
            "references_used": len(references),
            "fusion_weight_resnet18": self.w,
            "branches": {
                "resnet18": {
                    "logit": round(l1, 4),
                    "calibrated": round(c1, 4),
                    "probability": round(sigmoid(c1), 4),
                    "agrees": (c1 >= self.threshold) == genuine,
                },
                "cvt13": {
                    "logit": round(l2, 4),
                    "calibrated": round(c2, 4),
                    "probability": round(sigmoid(c2), 4),
                    "agrees": (c2 >= self.threshold) == genuine,
                },
            },
            "latency_ms": round(elapsed, 1),
            "device": self.device,
        }
