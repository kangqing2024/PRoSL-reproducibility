"""Verify the held-out benchmarks and measured screens in the PRoSL reviewer replay archive."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from analysis.degree_audit.verify import fit_mix, query_ap
from analysis.reviewer_external import verify_external

PARTITIONS = {"Original": "CV2", "Repeat": "repeat", "Third": "fresh"}
DEGREE_GRID = np.arange(51) / 50


def _compare(observed, reference):
    np.testing.assert_allclose(observed, reference, rtol=0, atol=2e-10, equal_nan=True)


def _archive_path(benchmark, partition, fold):
    return benchmark / "analysis" / "degree_audit" / f"archive_{PARTITIONS[partition]}_{fold}.npz"


def _verify_comparators(directory):
    scores = pd.read_csv(directory / "comparator_pair_scores.csv.gz")
    native_features = pd.read_csv(directory / "nsf_coverage.csv").mapped.to_numpy(bool)
    reference = pd.read_csv(directory / "comparator_folds.csv")
    for fold in reference.itertuples(index=False):
        panel = scores[scores.partition.eq(fold.partition) & scores.fold.eq(fold.fold)]
        scorers = ("s", "nsf")
        if fold.cohort == "NSF-native":
            endpoints = panel[["q", "p"]].to_numpy()
            panel = panel.loc[native_features[endpoints].all(axis=1)]
        elif fold.cohort == "Struct-covered":
            panel = panel.dropna(subset=["struct"])
            scorers += ("struct",)

        validation = panel[panel.split.eq("val")]
        test = panel[panel.split.eq("test")]
        query_ids, labels, degree = (test[key].to_numpy() for key in ("q", "y", "d"))
        degree_ap = query_ap(query_ids, labels, degree)
        np.testing.assert_array_equal(
            [len(validation), len(test), len(degree_ap)],
            [fold.val_pairs, fold.test_pairs, fold.test_queries],
        )
        _compare(degree_ap.mean(), fold.degree)
        for scorer in scorers:
            weight, fused = fit_mix(
                validation.q.to_numpy(), validation.y.to_numpy(), validation[scorer].to_numpy(),
                validation.d.to_numpy(), test[scorer].to_numpy(), degree,
            )
            raw_ap = query_ap(query_ids, labels, test[scorer].to_numpy()).mean()
            fused_ap = query_ap(query_ids, labels, fused).mean()
            _compare(
                [weight, raw_ap, fused_ap],
                [getattr(fold, f"{scorer}_weight"), getattr(fold, f"{scorer}_raw"), getattr(fold, scorer)],
            )


def _paralogue_edges(directory):
    identifiers = pd.read_csv(directory / "ensembl_mapping.csv").set_index("index")
    records = pd.read_csv(directory / "ensembl116_paralog.tsv", sep="\t")
    source, target, homology = records.columns
    mapped = identifiers.ensembl_gene_id.isin(records[source])
    indices = (
        identifiers.reset_index()
        .dropna(subset=["ensembl_gene_id"])
        .groupby("ensembl_gene_id")["index"].agg(list)
        .to_dict()
    )
    pairs = records.loc[
        records[homology].isin(["within_species_paralog", "other_paralog"]), [source, target]
    ]
    edges = {
        tuple(sorted((a, b)))
        for left, right in pairs.itertuples(index=False, name=None)
        for a in indices.get(left, [])
        for b in indices.get(right, [])
        if a != b
    }
    archived_edges = pd.read_csv(directory / "mapped_paralog_edges.tsv", sep="\t", header=None)
    if edges != set(archived_edges.itertuples(index=False, name=None)):
        raise ValueError("The mapped Ensembl paralogue graph differs from the archive.")
    return edges, mapped


def _verify_paralogue_ablation(directory, benchmark):
    edges, mapped = _paralogue_edges(directory)
    training = pd.read_csv(directory / "paralog_training.csv.gz")
    counts = pd.read_csv(directory / "paralog_flow.csv").set_index(["partition", "fold"])
    summary = pd.read_csv(directory / "paralog_summary.csv").set_index(["partition", "cohort"])
    folds = []
    for (partition, fold), train in training.groupby(["partition", "fold"]):
        mf_path = (
            benchmark / "analysis" / "calibration_audit"
            / f"published_SL2MF_{PARTITIONS[partition]}_{fold}.npz"
        )
        with np.load(_archive_path(benchmark, partition, fold)) as archive, np.load(mf_path) as mf:
            query_ids, labels, degree = (archive[key] for key in ("q", "y", "d"))
            validation_queries, validation_labels, validation_degree = (
                archive[key] for key in ("vq", "vy", "vd")
            )
            _, prosl = fit_mix(
                validation_queries, validation_labels, archive["vs"],
                validation_degree, archive["s"], degree,
            )
            _, sl2mf = fit_mix(
                validation_queries, validation_labels, mf["vs"],
                validation_degree, mf["s"], degree,
            )
        metrics = pd.DataFrame({
            name: query_ap(query_ids, labels, scores)
            for name, scores in (("prosl", prosl), ("degree", degree), ("sl2mf", sl2mf))
        })
        known = set(train.gene)
        related = {a for a, b in edges if b in known} | {b for a, b in edges if a in known}
        cohort = pd.Series("no annotated paralog", index=metrics.index)
        cohort.loc[metrics.index.isin(related)] = "has paralog"
        cohort.loc[~mapped.loc[metrics.index]] = "unmapped"
        expected = counts.loc[(partition, fold), ["all_queries", "main", "related", "unmapped"]]
        np.testing.assert_array_equal(
            [len(metrics), *(cohort.eq(label).sum() for label in
               ("no annotated paralog", "has paralog", "unmapped"))],
            expected.to_numpy(int),
        )
        folds.append(metrics.assign(cohort=cohort, partition=partition, fold=fold))

    reports = pd.concat(folds)
    columns = ["prosl", "degree", "sl2mf"]
    for (partition, cohort), report in reports.groupby(["partition", "cohort"]):
        mean_ap = report.groupby("fold")[columns].mean().mean()
        _compare(mean_ap, summary.loc[(partition, cohort), columns].to_numpy(float))


def _fusion_inputs(query_ids, learned, degree, method, validation):
    scores = pd.DataFrame({"learned": learned, "degree": np.log1p(degree)})
    by_query = scores.groupby(query_ids)
    if method == "RRF":
        ranks = by_query.rank(ascending=False, method="average")
        return 1 / (60 + ranks.to_numpy())
    if method == "query-z":
        scale = by_query.transform("std", ddof=0).clip(lower=1e-12)
        return ((scores - by_query.transform("mean")) / scale).to_numpy()
    return (scores.to_numpy() - validation.mean(axis=0)) / validation.std(axis=0).clip(1e-12)


def _mix(values, weight):
    return values[:, 0] * (1 - weight) + values[:, 1] * weight


def _hits_at_ten(candidates, scores):
    sorted_candidates = candidates.assign(score=scores).sort_values(
        ["q", "score", "p"], ascending=[True, False, True]
    )
    by_query = sorted_candidates.groupby("q")
    eligible = by_query.size().gt(10)
    return by_query.head(10).groupby("q").y.sum()[eligible].mean()


def _verification_panels(directory, external, archive, partition, fold):
    panels = {
        "Archived": tuple(archive[key] for key in ("q", "y", "s", "d")),
    }
    if partition == "Third":
        with np.load(directory / f"uniform_third_{fold}.npz") as uniform:
            panels["Third uniform"] = tuple(uniform[key] for key in ("q", "y", "s", "d"))
    if partition == "Repeat":
        for source, candidates in external[external.fold.eq(fold)].groupby("source"):
            if source in ("Jurkat", "K562", "MCF10A"):
                panels[source] = tuple(candidates[key].to_numpy() for key in ("q", "y", "PRoSL", "degree"))
    return panels


def _verify_fusion(directory, benchmark, external):
    reference = pd.read_csv(directory / "fusion_folds.csv")
    for (partition, fold), fold_results in reference.groupby(["partition", "fold"]):
        with np.load(_archive_path(benchmark, partition, fold)) as archive:
            queries, labels, learned, degree = (archive[key] for key in ("vq", "vy", "vs", "vd"))
            validation_scale = np.column_stack((learned, np.log1p(degree)))
            panels = _verification_panels(directory, external, archive, partition, fold)
        for method, rows in fold_results.groupby("fusion"):
            validation = _fusion_inputs(queries, learned, degree, method, validation_scale)
            weights = {
                "macro": max(DEGREE_GRID, key=lambda w: query_ap(queries, labels, _mix(validation, w)).mean()),
                "pooled": max(DEGREE_GRID, key=lambda w: average_precision_score(labels, _mix(validation, w))),
            }
            for row in rows.itertuples(index=False):
                query_ids, labels_test, learned_test, degree_test = panels[row.cohort]
                matrix = _fusion_inputs(query_ids, learned_test, degree_test, method, validation_scale)
                weight = weights[row.val_objective]
                score = _mix(matrix, weight)
                _compare(
                    [weight, query_ap(query_ids, labels_test, score).mean(), average_precision_score(labels_test, score)],
                    [row.weight, row.macro, row.pooled],
                )
                if np.isfinite(row.hits10):
                    candidates = external[external.source.eq(row.cohort) & external.fold.eq(fold)]
                    _compare(_hits_at_ten(candidates, score), row.hits10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_zip", type=Path, help="Path to PRoSL-reviewer-replay.zip")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="prosl-reviewer-replay-") as temporary:
        root = Path(temporary)
        with ZipFile(args.replay_zip) as bundle:
            bundle.extractall(root)

        benchmark, external, audit = (root / name for name in ("benchmark", "external", "closeout"))
        for name, destination in (("benchmark", benchmark), ("external", external)):
            with ZipFile(root / f"{name}-replay.zip") as bundle:
                bundle.extractall(destination)

        _verify_comparators(audit)
        print("Matched cold-start comparator coverage, validation weights, and test AP verified.")
        _verify_paralogue_ablation(audit, benchmark)
        print("Ensembl exclusion counts and matched query-macro AP verified.")
        _verify_fusion(audit, benchmark, pd.read_csv(external / "existing_external_predictions.csv.gz"))
        print("Alternative fusion weights, AP, and fixed-budget hits verified.")
        verify_external(external)
        print("Measured-screen summaries and paired intervals verified.")


if __name__ == "__main__":
    main()
