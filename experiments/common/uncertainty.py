"""Flip TTA and the voxel uncertainty scores (spec 0003, AC-3 to AC-5).

TTA: one pass per subset of the three spatial axes (T = 8). Each pass flips the input, predicts,
flips the probabilities back on the same axes, and the 8 maps are averaged BEFORE any threshold.
Mean and variance are streamed (Welford), so the 8 maps are never held at once.
"""
import numpy as np

from common.model import predict_probs

# spatial axes of a (C, X, Y, Z) array; () is the identity pass
FLIP_AXES = ((), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3))


def flip(a, axes):
    """a flipped on axes, as a contiguous copy (torch.as_tensor rejects negative strides)."""
    return np.ascontiguousarray(np.flip(a, axis=axes)) if axes else a


def tta_probs(model, image, cfg, device, predict=predict_probs):
    """Normalised image (4, X, Y, Z) -> (mean, var) of the 8 flipped back passes, each
    (3, X, Y, Z) float32. var is the population variance (ddof 0)."""
    mean = m2 = None
    for k, axes in enumerate(FLIP_AXES, start=1):
        p = flip(predict(model, flip(image, axes), cfg, device), axes).astype(np.float64)
        if mean is None:
            mean, m2 = p.copy(), np.zeros_like(p)
            continue
        delta = p - mean
        mean += delta / k
        m2 += delta * (p - mean)
    return mean.astype(np.float32), (m2 / len(FLIP_AXES)).astype(np.float32)


def binary_entropy(p, eps=1e-6):
    """H(p) = -p ln p - (1 - p) ln(1 - p) in nats, p clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def confidence_gap(p):
    """1 - max(p, 1 - p): the single pass confidence baseline of the proposal."""
    p = np.asarray(p, dtype=np.float64)
    return 1 - np.maximum(p, 1 - p)
