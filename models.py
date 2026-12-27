"""
Model definitions for the bias-aware CNN-Transformer signature verification ensemble.

Architectures reconstructed to match the saved thesis checkpoints exactly:

    embedding_head : LayerNorm(D) -> Linear(D, 256) -> ReLU -> Dropout -> Linear(256, 256)
    verifier       : Linear(512, 256) -> ReLU -> Dropout -> Linear(256, 1)

where D = 512 (ResNet-18) or 384 (CvT-13), and the verifier consumes the
concatenated pair feature [ |z_r - z_q| || z_r * z_q ] of size 2 * 256.

Branches:
    ResNet-18 + contrastive (seed 42)   test EER 0.0766 / AUC 0.9800
    CvT-13    + contrastive             test EER 0.0869 / AUC 0.9724
    (1,464 deduplicated writer-disjoint Hindi and Bengali test trials, 12 references per trial)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# --------------------------------------------------------------------------
# Apple-GPU (MPS) correctness fix
# --------------------------------------------------------------------------
# On MPS, some PyTorch versions return wrong values when .view() or a convolution
# receives a non-contiguous tensor, which happens inside the HuggingFace CvT layers.
# The thesis models were trained and scored with these two patches; without them
# the CvT-13 scores on MPS differ from the CPU by up to ~2.4 logits. The patches only
# change memory layout, never values, and have no effect on CPU or CUDA.

if not getattr(nn.Conv2d, "_contig_patched", False):
    _orig_conv_forward = nn.Conv2d.forward
    nn.Conv2d.forward = lambda self, x: _orig_conv_forward(self, x.contiguous())
    nn.Conv2d._contig_patched = True

if not getattr(torch.Tensor, "_view_patched", False):
    _base = getattr(torch._C, "TensorBase", None) or torch._C._TensorBase
    _orig_view = _base.view

    def _view_contiguous(self, *args, **kwargs):
        is_dtype_view = bool(kwargs) or (len(args) == 1 and isinstance(args[0], torch.dtype))
        if not is_dtype_view and self.device.type == "mps" and not self.is_contiguous():
            self = self.contiguous()
        return _orig_view(self, *args, **kwargs)

    torch.Tensor.view = _view_contiguous
    torch.Tensor._view_patched = True


# --------------------------------------------------------------------------
# Shared heads
# --------------------------------------------------------------------------

def build_embedding_head(in_dim: int, embed_dim: int, dropout: float) -> nn.Sequential:
    """Indices must be 0,1,4 to match saved keys."""
    return nn.Sequential(
        nn.LayerNorm(in_dim),                # 0  (weight/bias only, no running stats)
        nn.Linear(in_dim, embed_dim),        # 1
        nn.ReLU(inplace=True),               # 2
        nn.Dropout(dropout),                 # 3
        nn.Linear(embed_dim, embed_dim),     # 4
    )


def build_verifier(embed_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    """Indices must be 0,3 to match saved keys."""
    return nn.Sequential(
        nn.Linear(2 * embed_dim, hidden_dim),  # 0
        nn.ReLU(inplace=True),                 # 1
        nn.Dropout(dropout),                   # 2
        nn.Linear(hidden_dim, 1),              # 3
    )


def pair_feature(z_r: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
    """Symmetric pair representation: [ |z_r - z_q| || z_r * z_q ]."""
    return torch.cat([torch.abs(z_r - z_q), z_r * z_q], dim=1)


def _infer_dims(sd: dict) -> tuple[int, int, int]:
    """Return (backbone_dim, embed_dim, verifier_hidden) read from the checkpoint."""
    backbone_dim = sd["embedding_head.0.weight"].shape[0]
    embed_dim = sd["embedding_head.1.weight"].shape[0]
    verifier_hidden, verifier_in = sd["verifier.0.weight"].shape
    assert verifier_in == 2 * embed_dim, (
        f"verifier input {verifier_in} != 2*embed_dim {2 * embed_dim}")
    return backbone_dim, embed_dim, verifier_hidden


# --------------------------------------------------------------------------
# ResNet-18 branch
# --------------------------------------------------------------------------

class ResNet18Verifier(nn.Module):
    def __init__(self, embed_dim: int = 256, verifier_hidden: int = 256,
                 dropout: float = 0.3, l2_normalize: bool = True):
        super().__init__()
        backbone = torchvision.models.resnet18(weights=None)
        backbone.fc = nn.Identity()          # no params -> absent from state_dict
        self.backbone = backbone
        self.embedding_head = build_embedding_head(512, embed_dim, dropout)
        self.verifier = build_verifier(embed_dim, verifier_hidden, dropout)
        self.l2_normalize = l2_normalize

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.embedding_head(self.backbone(x))
        return F.normalize(z, p=2, dim=1) if self.l2_normalize else z

    def forward(self, x_r: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
        return self.verifier(pair_feature(self.embed(x_r), self.embed(x_q))).squeeze(1)


def load_resnet18(ckpt_path: str, device: str = "cpu",
                  l2_normalize: bool = True) -> ResNet18Verifier:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    backbone_dim, embed_dim, verifier_hidden = _infer_dims(sd)
    assert backbone_dim == 512, f"expected 512-d ResNet features, got {backbone_dim}"

    model = ResNet18Verifier(embed_dim, verifier_hidden, dropout=0.3,
                             l2_normalize=l2_normalize)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


# --------------------------------------------------------------------------
# CvT-13 branch
# --------------------------------------------------------------------------

class CvtBackbone(nn.Module):
    """Matches saved keys 'backbone.cvt.*' and 'backbone.layernorm.*'.

    Mirrors HuggingFace CvtForImageClassification: CvT-13's final stage carries a
    cls token, so the token is layer-normed and mean-reduced.
    """

    def __init__(self, feat_dim: int = 384):
        super().__init__()
        from transformers import CvtConfig, CvtModel
        self.cvt = CvtModel(CvtConfig(), add_pooling_layer=False)
        self.layernorm = nn.LayerNorm(feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cvt(x)
        cls = getattr(out, "cls_token_value", None)
        if cls is not None:                       # (B, 1, C)
            return self.layernorm(cls).mean(dim=1)
        h = out.last_hidden_state                 # (B, C, H, W)
        b, c, hh, ww = h.shape
        h = h.view(b, c, hh * ww).permute(0, 2, 1)
        return self.layernorm(h).mean(dim=1)


class Cvt13Verifier(nn.Module):
    def __init__(self, feat_dim: int = 384, embed_dim: int = 256,
                 verifier_hidden: int = 256, dropout: float = 0.4,
                 l2_normalize: bool = True):
        super().__init__()
        self.backbone = CvtBackbone(feat_dim)
        self.embedding_head = build_embedding_head(feat_dim, embed_dim, dropout)
        self.verifier = build_verifier(embed_dim, verifier_hidden, dropout)
        self.l2_normalize = l2_normalize

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.embedding_head(self.backbone(x))
        return F.normalize(z, p=2, dim=1) if self.l2_normalize else z

    def forward(self, x_r: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
        return self.verifier(pair_feature(self.embed(x_r), self.embed(x_q))).squeeze(1)


def load_cvt13(ckpt_path: str, device: str = "cpu",
               l2_normalize: bool = True) -> tuple[Cvt13Verifier, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    meta = {k: v for k, v in ck.items() if k != "state_dict"} if isinstance(ck, dict) else {}

    feat_dim, embed_dim, verifier_hidden = _infer_dims(sd)
    dropout = float(meta.get("dropout", 0.4) or 0.4)

    model = Cvt13Verifier(feat_dim, embed_dim, verifier_hidden, dropout,
                          l2_normalize=l2_normalize)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), meta
