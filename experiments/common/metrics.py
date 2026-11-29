"""Per region segmentation metrics with the one empty mask rule (spec 0002; protocol of Step 1).

Our own rule, fixed 2026-11-29 before any result (docs/architecture/system-overview.md):
both empty gives Dice 1, HD95 0. Exactly one empty gives Dice 0, HD95 = the image diagonal in mm,
computed from OUR audit's grid shape and spacing. Whether BraTS uses the same penalty is unverified.
Sensitivity is NaN when the truth is empty; precision is NaN when the prediction is empty.
"""
import math

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata

# The one grid of all 1251 labelled cases in OUR audit (data/audit-summary.md, a text copy of
# results/0000-data-audit/summary.md, run by the human 2026-11-29): every case 240x240x155
# at 1x1x1 mm. A new dataset or grid means a new audit and a new value here, never a copied one.
AUDIT_SHAPE = (240, 240, 155)
AUDIT_SPACING_MM = (1.0, 1.0, 1.0)


def image_diagonal_mm(shape, spacing):
    """Diagonal of the full (uncropped) image grid in mm: sqrt(sum((n_i * s_i)^2))."""
    return math.sqrt(sum((float(n) * float(s)) ** 2
                         for n, s in zip(shape, spacing, strict=True)))


# HD95 penalty for exactly one empty mask: 373.129... mm (summarize.py printed 373.13 mm)
HD95_EMPTY_MM = image_diagonal_mm(AUDIT_SHAPE, AUDIT_SPACING_MM)


def region_metrics(pred, gt, spacing, empty_hd95_mm=None, with_hd95=True):
    """Binary pred and gt (X, Y, Z), voxel spacing in mm. Returns a dict of the metrics.

    empty_hd95_mm None means HD95_EMPTY_MM; if that is unset too and exactly one mask is empty,
    this raises instead of inventing a number. with_hd95=False skips the distance (slow) and
    gives hd95_mm NaN for two non-empty masks; validation during training needs Dice only.
    """
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    tp = int((pred & gt).sum())
    gt_empty, pred_empty = n_gt == 0, n_pred == 0
    if gt_empty and pred_empty:
        dice, hd95 = 1.0, 0.0
    elif gt_empty or pred_empty:
        penalty = HD95_EMPTY_MM if empty_hd95_mm is None else empty_hd95_mm
        if penalty is None:
            raise ValueError("HD95 penalty for one empty mask is not set: run the audit and set "
                             "common.metrics.HD95_EMPTY_MM, or pass empty_hd95_mm")
        dice, hd95 = 0.0, float(penalty)
    else:
        dice = 2 * tp / (n_pred + n_gt)
        hd95 = math.nan if not with_hd95 else float(compute_hausdorff_distance(
            torch.from_numpy(pred)[None, None], torch.from_numpy(gt)[None, None],
            include_background=True, percentile=95, directed=False,
            spacing=[float(s) for s in spacing]).item())
    return {
        "dice": dice,
        "hd95_mm": hd95,
        "sensitivity": math.nan if gt_empty else tp / n_gt,
        "precision": math.nan if pred_empty else tp / n_pred,
        "gt_empty": gt_empty,
        "pred_empty": pred_empty,
    }


def neighbourhood(pred_wt, gt_wt, radius_vox):
    """Voxels within Euclidean distance radius_vox (in voxels) of the union of the predicted and
    reference WT (spec 0003, AC-7). An empty union gives an empty neighbourhood."""
    union = np.asarray(pred_wt, dtype=bool) | np.asarray(gt_wt, dtype=bool)
    if not union.any():
        return np.zeros(union.shape, dtype=bool)
    return distance_transform_edt(~union) <= radius_vox


def auroc(scores, is_error):
    """Rank based AUROC (Mann Whitney form, ties averaged) of scores for the positive class
    is_error. NaN when either class is absent."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(is_error, dtype=bool).ravel()
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (float(n1) * float(n0)))


def error_detection(pred, gt, score, neigh):
    """Error = pred differs from gt, inside neigh; AUROC of score for error (spec 0003, AC-7)."""
    neigh = np.asarray(neigh, dtype=bool)
    err = (np.asarray(pred, dtype=bool) != np.asarray(gt, dtype=bool))[neigh]
    a = auroc(np.asarray(score)[neigh], err)
    return {"auroc": a, "n_neigh": int(neigh.sum()), "n_err": int(err.sum()),
            "auroc_undefined": math.isnan(a)}
