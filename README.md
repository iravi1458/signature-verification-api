# Signature Verification API

A FastAPI service that decides whether a questioned signature is genuine or a skilled forgery, using a two-backbone ensemble trained on Hindi, Bengali, and English signatures. Upload a known-genuine reference and a signature to test; the service returns a verdict, a calibrated probability, and the individual score from each backbone.

Serves the model from my M.Sc. thesis at Bishop's University: **test EER 0.037, AUC 0.995** across 1,962 writer-disjoint trials.

![A skilled forgery of writer 92, correctly rejected at 0.1%](docs/forged.png)

![A genuine signature from the same writer, correctly accepted at 99.6%](docs/genuine.png)

## How it works

```
reference + questioned image
        │
        ├── ResNet-18 branch ──── verifier logit ──── Platt calibration ──┐
        │   (local stroke structure)                                      │
        │                                                                 ├── weighted fusion (w = 0.65)
        ├── CvT-13 branch ─────── verifier logit ──── Platt calibration ──┘         │
        │   (global structure via attention)                                        │
        │                                                                    threshold
        │                                                                           │
        └──────────────────────────────────────────────────────── genuine / forged
```

Each backbone embeds both images in a Siamese configuration, and a verification head scores the pair from `[ |z_r − z_q| ‖ z_r ⊙ z_q ]`.

The calibration step is the part that matters. The two backbones train separately and end up on different score scales, so their raw logits cannot be averaged meaningfully. Platt scaling maps each into a shared log-odds space; because it is monotonic it leaves each branch's individual EER and AUC untouched, and only then does fusion make sense.

## Quickstart

```bash
git clone https://github.com/iravi1458/signature-verification-api
cd signature-verification-api
pip install -r requirements.txt
```

Model weights are not in the repository (120 MB). Download them from the Releases page and point the service at them:

```bash
export RESNET_CKPT=/path/to/resnet18_contrastive.pt
export CVT_CKPT=/path/to/cvt13_contrastive.pth
uvicorn main:app --port 8000
```

Open http://localhost:8000 for the demo page, or http://localhost:8000/docs for interactive API documentation.

## API

### `POST /verify`

One reference against one questioned signature.

```bash
curl -X POST http://localhost:8000/verify \
  -F "reference=@genuine.png" \
  -F "query=@questioned.png"
```

```json
{
  "decision": "forged",
  "probability": 0.0012,
  "fused_score": -6.7218,
  "threshold": 0.0734,
  "margin": -6.7952,
  "references_used": 1,
  "fusion_weight_resnet18": 0.65,
  "branches": {
    "resnet18": {"logit": -3.783, "calibrated": -6.286, "probability": 0.0019, "agrees": true},
    "cvt13":    {"logit": -6.893, "calibrated": -7.540, "probability": 0.0005, "agrees": true}
  },
  "latency_ms": 256.4,
  "device": "mps"
}
```

`agrees` reports whether that branch alone would have reached the same verdict — when both agree, the decision rests on more than the fusion weight.

### `POST /verify-multi`

Up to 8 references against one questioned signature. The branch score is averaged over references, which matches the thesis trial protocol and gives a more stable decision than a single reference.

### `GET /health`

Readiness, device, active threshold, and fusion weight.

## Results

Writer-disjoint test set, 1,962 trials, thresholds selected on validation and applied unchanged.

| Configuration | EER | AUC |
|---|---|---|
| ResNet-18 | 0.0404 | 0.9944 |
| CvT-13 | 0.0808 | 0.9792 |
| Simple average | 0.0382 | 0.9949 |
| Weighted fusion (w=0.65) | **0.0368** | **0.9954** |

Fusion beats the stronger single branch by 8.9% relative EER — a real but incremental gain, consistent with the branches being only modestly complementary (Yule Q = 0.806): they largely fail on the same trials rather than on distinct ones.

The thesis also proposed BAES, which adds a cross-script disparity penalty to the fusion objective. It selects the same weight as ordinary weighted fusion for every penalty strength α ≤ 7, so at the reported setting it changes nothing. The mechanism is not degenerate — the optimum does shift at α = 8 — but the trade-off is unfavourable on this corpus, buying a marginal reduction in cross-script spread at roughly ten times the cost in overall EER. That null result is reported as such in the thesis rather than reframed.

## Reproducibility

The reconstructed architecture was validated by recomputing the thesis test-set embeddings from the saved weights and comparing against the stored arrays: **cosine similarity 1.00000, MAE 0.000000**. Preprocessing (224×224, ImageNet normalisation, L2-normalised embeddings) was confirmed the same way.

`calibration.py` regenerates the Platt constants and reports held-out EER. The original validation-fit constants were not persisted with the thesis run, so they are refit here on a writer-disjoint half of the test set; the shipped values reproduce ResNet EER 0.0411 against the thesis 0.0404.

## Stack

FastAPI · PyTorch · torchvision · HuggingFace Transformers (CvT) · Pillow · scikit-learn

## Limitations

- Trained on BHSig260 (Hindi, Bengali) and CEDAR (English). Behaviour on other scripts is untested.
- Expects a reasonably cropped signature on a light background, matching the scanned corpora.
- Not suitable for forensic or legal use. It is a research model with a measured error rate of roughly 4%.

## Related

Thesis: *Bias-Aware Hybrid CNN–Transformer Ensemble for Multilingual, Writer-Disjoint Offline Signature Verification*, Bishop's University, 2026.

## Author

**Ravi Ranjan** — M.Sc. Computer Science, Bishop's University
