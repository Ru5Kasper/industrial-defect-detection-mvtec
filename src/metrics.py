"""Shared image and region-level metrics for PaDiM and PatchCore."""
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


def _safe_auc(labels, scores):
    return float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else float('nan')


def aupro(masks, score_maps, max_fpr=0.30, steps=300):
    """Finite-grid AUPRO, equal weight per 8-connected region.

    Interpolate the PRO curve at the exact FPR cap; scores stay continuous.
    This is an approximation, not the exact all-score-threshold ROC curve.
    """
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(score_maps)
    if masks.ndim != 3 or masks.shape != scores.shape or not masks.size:
        raise ValueError('Expected nonempty matching N,H,W masks and scores')
    if not 0 < max_fpr <= 1 or steps < 2:
        raise ValueError('max_fpr must be in (0,1] and steps >= 2')
    if not np.isfinite(scores).all():
        raise ValueError('Anomaly scores must be finite')
    if not masks.any() or masks.all():
        return float('nan')
    normal = ~masks
    regions = []
    for mask in masks:
        labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]
        regions.append((labels.ravel(), np.bincount(labels.ravel())[1:]))
    points = [(0.0, 0.0)]  # threshold above the maximum
    for threshold in np.linspace(float(scores.max()), float(scores.min()), steps):
        predicted = scores >= threshold
        fpr = float(predicted[normal].mean())
        overlaps = []
        for prediction, (labels, areas) in zip(predicted, regions):
            if len(areas):
                hits = np.bincount(labels, weights=prediction.ravel(), minlength=len(areas)+1)[1:]
                overlaps.extend((hits / areas).tolist())
        pro = float(np.mean(overlaps))
        if fpr >= max_fpr:
            x0, y0 = points[-1]
            boundary = y0 + (pro-y0) * (max_fpr-x0) / (fpr-x0)
            points.append((max_fpr, boundary))
            break
        points.append((fpr, pro))
    xs, ys = np.asarray(points).T
    return float(np.trapezoid(ys, xs) / max_fpr)


def evaluate_predictions(labels, image_scores, masks, score_maps):
    return dict(image_auroc=_safe_auc(labels, image_scores),
                pixel_auroc=_safe_auc(np.asarray(masks).reshape(-1), np.asarray(score_maps).reshape(-1)),
                aupro=aupro(masks, score_maps))
