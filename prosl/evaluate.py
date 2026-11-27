"""Evaluate a PRoSL fold on its single-unseen-gene test candidates."""

import argparse
import csv
import sys
import numpy as np
from prosl.protocol import check_checkpoint, read_fold
from sklearn.metrics import average_precision_score, roc_auc_score
from prosl.model import predict
from prosl.train import pairs


def eligible_counts(labels, queries):
    _, groups = np.unique(queries, return_inverse=True)
    sizes = np.bincount(groups)
    positives = np.bincount(groups, weights=labels)
    mixed = (positives > 0) & (positives < sizes)
    return [int(mixed.sum()), int((mixed & (sizes > 10)).sum())]


def ranking_metrics(labels, scores, queries, partners):
    macro, precision, recall = [], [], []
    for gene in np.unique(queries):
        rows = np.flatnonzero(queries == gene)
        y = labels[rows]
        if y.min() == y.max():
            continue
        macro.append(average_precision_score(y, scores[rows]))
        if len(rows) > 10:
            order = np.lexsort((partners[rows], -scores[rows]))
            hits = y[order[:10]].sum()
            precision.append(hits / 10)
            recall.append(hits / y.sum())
    return [
        average_precision_score(labels, scores),
        roc_auc_score(labels, scores),
        *[np.mean(x) if x else float("nan") for x in (macro, precision, recall)],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("splits")
    parser.add_argument(
        "--protocol", help="Expected protocol name for a versioned checkpoint"
    )
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    split = read_fold(args.splits, args.fold)
    panel, labels = pairs(split, "test", orient=True)
    with np.load(args.checkpoint) as checkpoint:
        check_checkpoint(checkpoint, split, args.fold, args.protocol)
        scores = predict(checkpoint, *panel.T)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        (
            "AP",
            "AUROC",
            "macro_AP",
            "precision_at_10",
            "recall_at_10",
            "macro_queries",
            "top10_queries",
        )
    )
    writer.writerow(
        ranking_metrics(labels, scores, *panel.T) + eligible_counts(labels, panel[:, 0])
    )


if __name__ == "__main__":
    main()
