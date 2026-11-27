"""Pair scoring and validation-calibrated fusion for single-unseen-gene PRoSL."""

import numpy as np
from sklearn.metrics import average_precision_score


def signed_score(left, right):
    """Score paired endpoint vectors with one bias and 16 positive/negative axes."""
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 33:
        raise ValueError("Expected equally shaped (pairs, 33) endpoint vectors")
    product = left[:, 1:] * right[:, 1:]
    return left[:, 0] + right[:, 0] + product[:, :16].sum(1) - product[:, 16:].sum(1)


def fit_fusion(left, right, labels):
    """Select a convex mixture by validation AP after branch-wise scaling."""
    scale = np.array(
        [
            (v.mean(dtype=np.float64), max(v.std(dtype=np.float64), 1e-12))
            for v in (left, right)
        ]
    )
    grid = np.linspace(0, 1, 51)
    weight = max(
        grid, key=lambda w: average_precision_score(labels, fuse(left, right, scale, w))
    )
    return scale, weight


def fuse(left, right, scale, weight):
    first = (left.astype(np.float64) - scale[0, 0]) / scale[0, 1]
    second = (right.astype(np.float64) - scale[1, 0]) / scale[1, 1]
    return (1 - weight) * first + weight * second


def predict(checkpoint, query, partner):
    """Score oriented pairs from a fold-specific endpoint embedding checkpoint."""
    if np.any(checkpoint["seen"][query]) or not np.all(checkpoint["seen"][partner]):
        raise ValueError("Expected an unseen query and a training-observed partner")
    scores = [
        branch_score(checkpoint, query, partner, branch)
        for branch in ("module", "position", "role")
    ]
    base = fuse(*scores[:2], checkpoint["scale_1"], checkpoint["weight_1"])
    learned = fuse(base, scores[2], checkpoint["scale_2"], checkpoint["weight_2"])
    if "degree_weight" in checkpoint:
        prior = np.log1p(checkpoint["partner_degree"][partner])
        return fuse(learned, prior, checkpoint["degree_scale"], checkpoint["degree_weight"])
    return learned


def branch_score(checkpoint, query, partner, branch):
    ensemble = []
    for i in range(2):
        prefix = f"{branch}_{i}"
        left = checkpoint[prefix + "_query"][query]
        right = checkpoint[prefix + "_partner"][partner]
        ensemble.append(signed_score(left, right) + checkpoint[prefix + "_offset"])
    return np.mean(ensemble, axis=0)
