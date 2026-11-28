"""PatchCore adapter for the shared project metric implementation."""
import numpy as np
from src.metrics import _safe_auc, aupro


def safe_auc(labels, scores):
    return _safe_auc(np.asarray(labels).reshape(-1), np.asarray(scores).reshape(-1))


def compute_aupro(masks, score_maps, max_fpr=0.30, thresholds=300):
    return aupro(masks, score_maps, max_fpr=max_fpr, steps=thresholds)


def evaluate(labels, image_scores, masks, score_maps, max_fpr=0.30, thresholds=300):
    return dict(image_auroc=safe_auc(labels, image_scores),
                pixel_auroc=safe_auc(masks, score_maps),
                aupro=compute_aupro(masks, score_maps, max_fpr, thresholds))
