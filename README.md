# Signature Verification API

A FastAPI service that decides whether a questioned signature is genuine or a skilled forgery, using a two-backbone ensemble trained on Hindi, Bengali, and English signatures. Upload a known-genuine reference and a signature to test; the service returns a verdict, a calibrated probability, and the individual score from each backbone.

Serves the configuration reported in my M.Sc. thesis at Bishop's University (seed-42 pair, Chapter 4): **test EER 5.51%, AUC 0.988** on 1,464 deduplicated writer-disjoint Hindi and Bengali trials with 12 references per trial, at a threshold fixed on validation writers.

![A skilled forgery examined against a genuine reference and rejected](docs/forged.png)

![A genuine signature from the same writer, accepted](docs/genuine.png)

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
export RESNET_CKPT=/path/to/resnet18_contrastive_seed42.pt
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

The response contains:

| Field | Meaning |
|---|---|
| `decision` | `genuine` or `forged`, at the validation threshold |
| `probability` | calibrated probability that the query is genuine |
| `fused_score`, `threshold`, `margin` | fused log-odds, the decision threshold, and their difference |
| `references_used` | number of references averaged |
| `fusion_weight_resnet18` | weight on the ResNet-18 branch (0.65) |
| `branches` | each branch's raw logit, calibrated score, probability, and `agrees` |
| `latency_ms`, `device` | timing and hardware |

`agrees` reports whether that branch alone would have reached the same verdict — when both agree, the decision rests on more than the fusion weight.

### `POST /verify-multi`

Up to 12 references against one questioned signature. The branch score is averaged over references, as in the thesis trial protocol, which uses 12 references per trial; the calibration and threshold were fitted on 12-reference trials, so fewer references give a less stable score.

### `GET /health`

Readiness, device, active threshold, and fusion weight.

## Results

Seed-42 pair, 1,464 deduplicated writer-disjoint Hindi and Bengali test trials (39 test writers), 12 references per trial. Calibration, fusion weight and threshold are all selected on the validation writers and applied unchanged.

| Configuration | EER | AUC |
|---|---|---|
| ResNet-18 | 7.66% | 0.9800 |
| CvT-13 | 8.69% | 0.9724 |
| Weighted fusion (w = 0.65) | **5.51%** | **0.9875** |

At the validation threshold the fused system has FAR 6.73% and FRR 4.31%. Over five independently trained pairs, fusion lowers the EER of ResNet-18 in every pair, from a mean of 6.26% to 4.56%.

**English (CEDAR).** The models are trained on Hindi, Bengali and English, but results are reported on Hindi and Bengali only. In CEDAR, genuine signatures were scanned on a grey background and forgeries on a white one; with the background removed, the English EER of both branches rises from 0% to about 48%, so English decisions reflect the scans, not the signatures. Treat English outputs from this service accordingly.

The thesis also proposes Bias-Aware Ensemble Selection (BAES), which adds the cross-script spread of validation EER to the selection of the fusion weight. For this pair the accuracy-selected weight (0.65) is also the most balanced across scripts, so BAES selects it as well.

## Reproducibility

`calibrate.py` regenerates `calibration.json` from the thesis validation scores of the seed-42 pair and reports the test error rates at the validation threshold (EER 5.51%, FAR 6.73%, FRR 4.31% on the Hindi and Bengali trials). Nothing is fitted on test trials.

## Stack

FastAPI · PyTorch · torchvision · HuggingFace Transformers (CvT) · Pillow · scikit-learn

## Limitations

- Trained on BHSig260 (Hindi, Bengali) and CEDAR (English). Behaviour on other scripts is untested.
- Expects a reasonably cropped signature on a light background, matching the scanned corpora.
- Not suitable for forensic or legal use. It is a research model with a measured test EER of 5.51% on Hindi and Bengali.

## Related

Thesis: *Bias-Aware Hybrid CNN–Transformer Ensemble for Multilingual, Writer-Disjoint Offline Signature Verification*, Bishop's University, 2026.

## Author

**Ravi Ranjan** — M.Sc. Computer Science, Bishop's University
