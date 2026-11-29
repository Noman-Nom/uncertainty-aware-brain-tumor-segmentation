"""Flip TTA and uncertainty scores (spec 0003, AC-3 to AC-5). No data, no GPU."""
import math

import numpy as np
import pytest
import torch
from common.metrics import auroc
from common.model import predict_probs
from common.uncertainty import FLIP_AXES, binary_entropy, confidence_gap, flip, tta_probs

CFG = {"infer": {"roi": [8, 8, 8], "sw_batch_size": 1, "overlap": 0.5}, "train": {"amp": False}}
CPU = torch.device("cpu")


@pytest.fixture
def pointwise():
    """A 1x1x1 convolution: flipping commutes with it, so TTA must equal the single pass."""
    torch.manual_seed(0)
    return torch.nn.Conv3d(4, 3, kernel_size=1).eval()


@pytest.fixture
def image():
    # a non symmetric toy volume, odd sizes on purpose
    return np.random.default_rng(0).normal(size=(4, 10, 12, 9)).astype(np.float32)


def test_flip_axes_are_the_8_subsets_of_the_spatial_axes():
    assert len(FLIP_AXES) == 8 and len(set(FLIP_AXES)) == 8
    assert FLIP_AXES[0] == ()
    assert all(set(a) <= {1, 2, 3} for a in FLIP_AXES)


def test_flip_is_contiguous_and_undoes_itself(image):
    f = flip(image, (1, 3))
    assert f.flags["C_CONTIGUOUS"]
    assert np.array_equal(flip(f, (1, 3)), image)


def test_tta_equals_single_pass_for_a_pointwise_net(pointwise, image):
    single = predict_probs(pointwise, image, CFG, CPU)
    mean, var = tta_probs(pointwise, image, CFG, CPU)
    assert mean.shape == var.shape == single.shape == (3, 10, 12, 9)
    assert mean.dtype == var.dtype == np.float32
    assert np.abs(mean - single).max() <= 1e-6
    assert var.max() <= 1e-10


def test_identity_pass_equals_single_pass_exactly_on_cpu(pointwise, image):
    a = predict_probs(pointwise, flip(image, FLIP_AXES[0]), CFG, CPU)
    assert np.array_equal(a, predict_probs(pointwise, image, CFG, CPU))


def test_averaging_without_flip_back_differs(pointwise, image):
    """The wrong TTA (no flip back) gives a different map, so the test above would catch it."""
    single = predict_probs(pointwise, image, CFG, CPU)
    wrong = np.mean([predict_probs(pointwise, flip(image, a), CFG, CPU) for a in FLIP_AXES], 0)
    assert np.abs(wrong - single).max() > 1e-3


def test_streamed_mean_and_population_variance():
    """Pass k returns the constant k (0..7): mean 3.5, population variance 5.25."""
    calls = iter(range(8))

    def fake(model, x, cfg, device):
        return np.full((3, *x.shape[1:]), float(next(calls)), dtype=np.float32)

    mean, var = tta_probs(None, np.zeros((4, 3, 3, 3), np.float32), CFG, CPU, predict=fake)
    assert np.allclose(mean, 3.5) and np.allclose(var, np.var(np.arange(8)))
    assert math.isclose(float(var[0, 0, 0, 0]), 5.25, rel_tol=1e-6)


def test_binary_entropy_known_values():
    assert math.isclose(float(binary_entropy(0.5)), math.log(2), rel_tol=1e-12)
    assert float(binary_entropy(0.0)) < 1e-4 and float(binary_entropy(1.0)) < 1e-4
    p = np.linspace(0, 1, 11)
    assert np.allclose(binary_entropy(p), binary_entropy(1 - p))
    assert np.isfinite(binary_entropy(p)).all()


def test_confidence_gap_known_values():
    assert np.allclose(confidence_gap([0.5, 0.9, 0.1, 1.0]), [0.5, 0.1, 0.1, 0.0])


def test_confidence_gap_and_entropy_give_the_same_auroc():
    """Spec 0003, Consequences: for one sigmoid probability the two scores rank alike."""
    rng = np.random.default_rng(1)
    p = rng.uniform(size=500)
    err = rng.uniform(size=500) < 0.3
    assert math.isclose(auroc(binary_entropy(p), err), auroc(confidence_gap(p), err))
