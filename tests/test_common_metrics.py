"""Spec 0002, AC-4: the empty mask rule and toy cases with known answers."""
import math

import numpy as np
import pytest
from common import metrics
from common.metrics import image_diagonal_mm, region_metrics

SP = (1.0, 1.0, 1.0)
PENALTY = 99.0  # a stand-in; the real value comes from our audit


def vol(*points, shape=(12, 12, 12)):
    v = np.zeros(shape, bool)
    for p in points:
        v[p] = True
    return v


def test_image_diagonal_toy():
    # 3-4-12 box: sqrt(9 + 16 + 144) = 13
    assert image_diagonal_mm((3, 4, 12), (1, 1, 1)) == pytest.approx(13.0)
    assert image_diagonal_mm((3, 2, 6), (1, 2, 2)) == pytest.approx(13.0)


# covers: AC-4. The penalty comes from our audit's one grid (240x240x155 at 1 mm).
def test_penalty_is_the_diagonal_of_the_audit_grid():
    assert metrics.AUDIT_SHAPE == (240, 240, 155) and metrics.AUDIT_SPACING_MM == (1, 1, 1)
    assert metrics.HD95_EMPTY_MM == math.sqrt(240**2 + 240**2 + 155**2)
    assert round(metrics.HD95_EMPTY_MM, 2) == 373.13


def test_one_empty_without_a_penalty_raises(monkeypatch):
    monkeypatch.setattr(metrics, "HD95_EMPTY_MM", None)
    with pytest.raises(ValueError, match="HD95 penalty"):
        region_metrics(vol(), vol((1, 1, 1)), SP)


def test_penalty_constant_is_used_when_set(monkeypatch):
    monkeypatch.setattr(metrics, "HD95_EMPTY_MM", 12.5)
    assert region_metrics(vol(), vol((1, 1, 1)), SP)["hd95_mm"] == 12.5


def test_both_empty():
    m = region_metrics(vol(), vol(), SP)
    assert (m["dice"], m["hd95_mm"]) == (1.0, 0.0)
    assert math.isnan(m["sensitivity"]) and math.isnan(m["precision"])
    assert m["gt_empty"] and m["pred_empty"]


def test_truth_empty():
    m = region_metrics(vol((1, 1, 1)), vol(), SP, empty_hd95_mm=PENALTY)
    assert (m["dice"], m["hd95_mm"]) == (0.0, PENALTY)
    assert math.isnan(m["sensitivity"]) and m["precision"] == 0.0
    assert m["gt_empty"] and not m["pred_empty"]


def test_prediction_empty():
    m = region_metrics(vol(), vol((1, 1, 1)), SP, empty_hd95_mm=PENALTY)
    assert (m["dice"], m["hd95_mm"]) == (0.0, PENALTY)
    assert m["sensitivity"] == 0.0 and math.isnan(m["precision"])
    assert not m["gt_empty"] and m["pred_empty"]


def test_dice_075():
    gt = vol((5, 5, 5), (5, 5, 6), (5, 6, 5), (5, 6, 6))
    pred = vol((5, 5, 5), (5, 5, 6), (5, 6, 5), (6, 6, 6))
    m = region_metrics(pred, gt, SP)
    assert m["dice"] == pytest.approx(0.75)
    assert m["sensitivity"] == pytest.approx(0.75) and m["precision"] == pytest.approx(0.75)


def test_hd95_3mm():
    m = region_metrics(vol((5, 5, 8)), vol((5, 5, 5)), SP)
    assert m["hd95_mm"] == pytest.approx(3.0) and m["dice"] == 0.0


def test_hd95_uses_spacing():
    m = region_metrics(vol((5, 5, 8)), vol((5, 5, 5)), (1.0, 1.0, 2.0))
    assert m["hd95_mm"] == pytest.approx(6.0)


def test_without_hd95_gives_nan():
    assert math.isnan(region_metrics(vol((5, 5, 8)), vol((5, 5, 5)), SP,
                                     with_hd95=False)["hd95_mm"])
