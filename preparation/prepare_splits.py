"""Regenerate the two historical three-fold partitions from prepared graphs."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.model_selection import KFold
from prosl.protocol import validate, metadata

DEGREE_BINS = [1, 4, 9, 17, 33, 65, 129, 257]


def adjacency(edges, n):
    upper = sparse.csr_matrix(
        (np.ones(len(edges), dtype=np.float32), edges.T), shape=(n, n)
    )
    return upper + upper.T


def control_buckets(pool, degree_bins, coverage, targets):
    groups = {}
    for gene in pool:
        groups.setdefault((degree_bins[gene], coverage[gene]), []).append(gene)
    return {
        target: [
            (choice, np.asarray(groups[choice]))
            for choice in sorted(
                groups,
                key=lambda choice: (
                    abs(target[0] - choice[0]),
                    target[1] != choice[1],
                    choice,
                ),
            )
        ]
        for target in targets
    }


def find_control(anchor, options, blocked, n, rng):
    for group, genes in options:
        for candidate in rng.choice(genes, size=min(64, len(genes)), replace=False):
            i, j = sorted((anchor, candidate))
            if i != j and i * n + j not in blocked:
                return (i, j), group
        if len(genes) > 64:
            for candidate in rng.permutation(genes):
                i, j = sorted((anchor, candidate))
                if i != j and i * n + j not in blocked:
                    return (i, j), group
    return None


def replace_both(anchor_options, partner_options, blocked, n, rng):
    for anchor_group, genes in anchor_options:
        for anchor in rng.permutation(genes):
            match = find_control(anchor, partner_options, blocked, n, rng)
            if match is not None:
                pair, partner_group = match
                return pair, anchor_group, partner_group
    return None


def sample_controls(
    pos, refs, seen, degree_bins, coverage, known_block, n, rng, cold_pool=None
):
    targets = {(degree_bins[gene], coverage[gene]) for gene in pos.ravel()}
    warm = control_buckets(refs, degree_bins, coverage, targets)
    cold = (
        control_buckets(cold_pool, degree_bins, coverage, targets)
        if cold_pool is not None
        else warm
    )
    pairs = []
    mismatched = 0
    alternate = 0
    both = 0
    for _ in range(3):
        for first, second in pos[rng.permutation(len(pos))]:
            if cold_pool is not None:
                anchor, partner = (second, first) if seen[first] else (first, second)
            else:
                anchor, partner = (
                    (first, second) if rng.integers(2) else (second, first)
                )
            for side, (fixed, replaced, buckets) in enumerate(
                ((anchor, partner, warm), (partner, anchor, cold))
            ):
                target = (degree_bins[replaced], coverage[replaced])
                match = find_control(fixed, buckets[target], known_block, n, rng)
                if match is None:
                    continue
                (i, j), group = match
                known_block.add(i * n + j)
                pairs.append((i, j))
                mismatched += int(group != target)
                alternate += side
                break
            else:
                anchor_group = (degree_bins[anchor], coverage[anchor])
                partner_group = (degree_bins[partner], coverage[partner])
                match = replace_both(
                    cold[anchor_group], warm[partner_group], known_block, n, rng
                )
                if match is None:
                    raise RuntimeError(f"No eligible control for ({first}, {second})")
                (i, j), group1, group2 = match
                known_block.add(i * n + j)
                pairs.append((i, j))
                mismatched += int(group1 != anchor_group or group2 != partner_group)
                both += 1
    return np.asarray(pairs, dtype=np.int64), mismatched, alternate, both


def make_folds(n, go, positive, known, seed):
    for number, (outer, test_cold) in enumerate(
        KFold(3, shuffle=True, random_state=seed).split(np.arange(n)), 1
    ):
        rng = np.random.default_rng(seed + number)
        val_cold = np.sort(
            rng.choice(outer, size=round(len(outer) * 0.15), replace=False)
        )
        allowed = np.ones(n, dtype=bool)
        allowed[np.concatenate((val_cold, test_cold))] = False
        train = positive[allowed[positive].all(axis=1)]
        degree = np.bincount(train.ravel(), minlength=n)
        seen = degree > 0
        refs = np.flatnonzero(seen)
        is_val = np.isin(positive, val_cold)
        is_test = np.isin(positive, test_cold)
        val = positive[(is_val & seen[positive[:, ::-1]]).any(axis=1)]
        test = positive[(is_test & seen[positive[:, ::-1]]).any(axis=1)]
        coverage = sum(
            (1 << i) * (graph[:, refs].getnnz(axis=1) > 0) for i, graph in enumerate(go)
        )
        blocked = set(known.tolist())
        bins = np.digitize(degree, DEGREE_BINS)
        split = dict(
            degree=degree,
            positive_shards=np.arange(len(train)) % 5,
            val_cold=val_cold,
            test_cold=test_cold,
        )
        for role, pos, pool in (
            ("train", train, None),
            ("val", val, val_cold),
            ("test", test, test_cold),
        ):
            neg, mismatch, alternate, both = sample_controls(
                pos, refs, seen, bins, coverage, blocked, n, rng, pool
            )
            split[f"{role}_pos"] = pos
            split[f"{role}_neg"] = neg
            split[f"{role}_matching_fallback"] = np.array(mismatch)
            split[f"{role}_alternate_endpoint"] = np.array(alternate)
            split[f"{role}_both_endpoints_replaced"] = np.array(both)
        yield split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "manifests" / "benchmark_fingerprints.json").read_text()
    )["splits"]
    with np.load(args.graphs) as z:
        symbols = z["symbols"]
        n = len(symbols)
        go = [adjacency(z[k], n) for k in ("bp", "cc")]
        known = z["known"].astype(np.int64)
        for label, seed in (("CV2", 42), ("repeat", 59130721)):
            arrays = {}
            for i, split in enumerate(
                make_folds(n, go, z["positives"], known[:, 0] * n + known[:, 1], seed),
                1,
            ):
                validate(split, symbols)
                if (
                    metadata(split, symbols, i, label)["split_digest"]
                    != expected[label][i - 1]
                ):
                    raise ValueError(f"Different benchmark split: {label} fold {i}")
                arrays.update({f"fold{i}_{k}": v for k, v in split.items()})
            np.savez_compressed(args.output / f"{label}.npz", **arrays)


if __name__ == "__main__":
    main()
