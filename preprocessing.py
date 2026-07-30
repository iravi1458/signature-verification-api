"""
Image preprocessing for offline signature verification.

Confirmed against the thesis run by exact reproduction of saved test embeddings
(cosine similarity 1.00000, MAE 0.000000):

    Resize(224, 224) -> Grayscale(3ch) -> ToTensor -> Normalize(ImageNet)

Grayscale conversion is a no-op for the original single-channel .tif corpus, but
is kept so that colour photographs of signatures preprocess identically.
"""

from __future__ import annotations

import io

import torch
import torchvision.transforms as T
from PIL import Image

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_image(source: str | bytes | Image.Image) -> Image.Image:
    """Accept a file path, raw bytes (as from an HTTP upload), or a PIL Image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    return img.convert("RGB")


def preprocess(source: str | bytes | Image.Image) -> torch.Tensor:
    """Return a (1, 3, 224, 224) tensor ready for a model."""
    return TRANSFORM(load_image(source)).unsqueeze(0)


def preprocess_batch(sources: list) -> torch.Tensor:
    """Return a (N, 3, 224, 224) tensor."""
    return torch.stack([TRANSFORM(load_image(s)) for s in sources])
