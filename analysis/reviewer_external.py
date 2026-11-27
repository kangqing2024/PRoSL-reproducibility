"""Replay published measured-screen summaries from frozen per-candidate scores."""

from hashlib import file_digest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

METHODS = ("degree", "sl2mf", "prosl")


def _paired_interval(by_query, left, right):
    differences = (by_query[left] - by_query[right]).unstack("fold").to_numpy()
    rng = np.random.default_rng(90471)
    samples = rng.integers(len(differences), size=(4000, len(differences)))
    estimates = []
    for sample in samples:
        observations = differences[sample]
        if np.isfinite(observations).any(axis=0).all():
            estimates.append(np.nanmean(observations, axis=0).mean())
    return np.quantile(estimates, [0.025, 0.975])


def _verify_summary(metrics, reference_path, query_column):
    for reference in pd.read_csv(reference_path).itertuples(index=False):
        subset = metrics.loc[metrics.metric.eq(reference.metric)]
        if hasattr(reference, "source"):
            subset = subset.loc[
                subset.source.eq(reference.source) & subset.cohort.eq(reference.cohort)
            ]
        by_query = subset.pivot(
            index=[query_column, "fold"], columns="method", values="value"
        )
        means = by_query.groupby(level="fold").mean().mean()
        left, right = means[reference.left], means[reference.right]
        lo, hi = _paired_interval(by_query, reference.left, reference.right)
        np.testing.assert_allclose(
            [left, right, left - right, lo, hi],
            [reference.left_mean, reference.right_mean, reference.delta, reference.lo, reference.hi],
            rtol=0,
            atol=1e-10,
        )


def _legacy_metrics(pairs):
    rows = []
    for (source, fold, query), candidates in pairs.groupby(["source", "fold", "q"]):
        has_both_labels = candidates.y.nunique() == 2
        for method in METHODS:
            if has_both_labels:
                ap = average_precision_score(candidates.y, candidates[method])
                rows.append((source, "all_mixed", "macro", query, fold, method, ap))
            if len(candidates) > 10:
                top = candidates.sort_values([method, "p"], ascending=[False, True]).head(10)
                hits = top.y.sum()
                rows.append((source, "top10", "hits10", query, fold, method, hits))
                if has_both_labels:
                    rows.extend([
                        (source, "matched_mixed_top10", "hits10", query, fold, method, hits),
                        (source, "matched_mixed_top10", "macro", query, fold, method, ap),
                    ])
    return pd.DataFrame(
        rows, columns=["source", "cohort", "metric", "q", "fold", "method", "value"]
    )


def _isogenic_metrics(pairs):
    rows = []
    for (driver, _, fold), candidates in pairs.groupby(["driver", "source", "fold"]):
        for method in METHODS:
            top = candidates.sort_values([method, "p"], ascending=[False, True]).head(10)
            metrics = {
                "hits10": top.tail99.sum(),
                "hits10_95": top.tail95.sum(),
                "percentile": top.percentile.mean(),
                "ap": average_precision_score(candidates.tail99, candidates[method]),
            }
            rows.extend((driver, fold, method, metric, value) for metric, value in metrics.items())
    return pd.DataFrame(rows, columns=["driver", "fold", "method", "metric", "value"])


def verify_external(directory):
    """Check query-level AP, fixed-budget hits and paired screen intervals."""
    measured = pd.read_csv(directory / "existing_external_predictions.csv.gz")
    _verify_summary(_legacy_metrics(measured), directory / "existing_external_summary.csv", "q")

    score_path = directory / "desjardins_frozen_scores.csv.gz"
    expected_digest = (directory / "desjardins_frozen_scores.sha256").read_text().strip()
    with score_path.open("rb") as handle:
        actual_digest = file_digest(handle, "sha256").hexdigest()
    if actual_digest != expected_digest:
        raise ValueError("The frozen isogenic score checksum does not match.")

    join_key = ["source", "fold", "sheet_row"]
    frozen = pd.read_csv(score_path).set_index(join_key)
    isogenic = pd.read_csv(directory / "desjardins_predictions.csv.gz").set_index(join_key)
    np.testing.assert_allclose(
        isogenic[list(METHODS)],
        frozen.loc[isogenic.index, list(METHODS)],
        rtol=0,
        atol=1e-10,
    )
    observed_counts = (len(isogenic), isogenic.driver.nunique(), isogenic.tail99.sum())
    if observed_counts != (10956, 9, 178):
        raise ValueError(f"Unexpected isogenic screening counts: {observed_counts}")
    for cutoff in (95, 99):
        hit = (isogenic.percentile > cutoff / 100) & (isogenic.contrast > 0)
        np.testing.assert_array_equal(isogenic[f"tail{cutoff}"], hit)
    _verify_summary(
        _isogenic_metrics(isogenic.reset_index()),
        directory / "desjardins_summary.csv",
        "driver",
    )
