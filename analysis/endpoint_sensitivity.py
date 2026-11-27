"""Replay the exploratory continuous GI and relaxed HCT116 endpoints."""

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from analysis.reviewer_external import METHODS

GI_MEMBER = "final-checks/horlbeck_frozen_gi_join.csv.gz"
ASSAYS = {"Cas12a": "wolf", "Cas9": "wolf_cas9"}
THRESHOLDS = (-0.6, -0.4, -0.2)
BUDGET = 10


def _read_csv(bundle, member):
    if member not in bundle.namelist():
        raise ValueError(f"Missing {member}. Use the final reviewer replay archive.")
    with bundle.open(member) as stream:
        return pd.read_csv(stream, compression="gzip")


def _summarize(rows, assay, metric, threshold=None, positives=None):
    means = pd.DataFrame(rows).groupby("fold")[list(METHODS)].mean().mean()
    return {
        "assay": assay,
        "metric": metric,
        "threshold": threshold,
        "lists": len(rows),
        "positives": positives,
        **means.to_dict(),
    }


def _continuous(pairs):
    np.testing.assert_array_equal(pairs.gi.le(-3), pairs.y.astype(bool))
    for assay, panel in pairs.groupby("source"):
        graded = []
        correlations = []
        for (fold, _), candidates in panel.groupby(["fold", "q"]):
            if len(candidates) <= BUDGET:
                continue

            strength = -candidates.gi.to_numpy()
            gains = strength.clip(min=0)
            scores = {name: candidates[name].to_numpy() for name in METHODS}
            if gains.max() > 0:
                values = {
                    name: ndcg_score(gains[None, :], score[None, :], k=BUDGET)
                    for name, score in scores.items()
                }
                graded.append({"fold": fold, **values})
            if np.ptp(strength) > 0 and all(np.ptp(score) > 0 for score in scores.values()):
                values = {name: spearmanr(strength, score).statistic for name, score in scores.items()}
                correlations.append({"fold": fold, **values})

        yield _summarize(graded, assay, "NDCG@10")
        yield _summarize(correlations, assay, "Spearman")


def _relaxed(pairs, assay):
    qualified = pairs.loc[pairs.qualified]
    sizes = qualified.groupby(["fold", "q"]).p.transform("size")
    cohort = qualified.loc[sizes.gt(BUDGET)]
    top_indices = {
        name: cohort.sort_values([name, "p"], ascending=[False, True])
        .groupby(["fold", "q"]).head(BUDGET).index
        for name in METHODS
    }

    original_criteria = cohort.native & cohort.double_lfc.lt(-1.0)
    for threshold in THRESHOLDS:
        hit = original_criteria & cohort.delta_lfc.lt(threshold)
        if threshold == THRESHOLDS[0]:
            np.testing.assert_array_equal(hit, cohort.stringent)

        by_method = {}
        for name, indices in top_indices.items():
            selected = cohort.loc[indices]
            by_method[name] = hit.loc[indices].groupby([selected.fold, selected.q]).sum()
        rows = pd.DataFrame(by_method).reset_index()
        yield _summarize(rows, assay, "Hits@10", threshold, int(hit.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_zip", type=Path, help="Path to the final PRoSL-reviewer-replay.zip")
    args = parser.parse_args()

    with ZipFile(args.replay_zip) as bundle:
        rows = list(_continuous(_read_csv(bundle, GI_MEMBER)))
        for assay, stem in ASSAYS.items():
            member = f"external-locked/{stem}_pair_predictions.csv.gz"
            rows.extend(_relaxed(_read_csv(bundle, member), assay))

    summary = pd.DataFrame(rows).astype({"positives": "Int64"})
    summary.to_csv(sys.stdout, index=False, float_format="%.4f", lineterminator="\n")


if __name__ == "__main__":
    main()
