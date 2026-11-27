"""Validate the single-unseen protocol and bind evaluation to the fitted fold."""

import hashlib
import warnings

import numpy as np


def read_fold(path, fold):
    prefix = f"fold{fold}_"
    with np.load(path) as archive:
        return {
            key[len(prefix) :]: archive[key]
            for key in archive
            if key.startswith(prefix)
        }


def digest(arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def validate(split, symbols):
    n = len(symbols)
    if len(np.unique(symbols)) != n:
        raise ValueError("Gene symbols must be unique")
    blocks = []
    for part in ("train", "val", "test"):
        for label in ("pos", "neg"):
            key = f"{part}_{label}"
            a = np.asarray(split.get(key))
            if (
                a.ndim != 2
                or a.shape[1] != 2
                or not len(a)
                or a.dtype.kind not in "iu"
                or a.min() < 0
                or a.max() >= n
            ):
                raise ValueError(f"Missing or invalid pair array: {key}")
            if np.any(a[:, 0] == a[:, 1]):
                raise ValueError(f"Self-pair in {key}")
            lo, hi = np.sort(a.astype(np.int64), axis=1).T
            blocks.append(lo * n + hi)
    keys = np.concatenate(blocks)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Repeated undirected pair across rows, labels or partitions")
    seen = np.unique(np.concatenate((split["train_pos"], split["train_neg"])))
    cold_sets = []
    for part in ("val", "test"):
        cold = np.asarray(split.get(f"{part}_cold"))
        if (
            cold.ndim != 1
            or not len(cold)
            or cold.dtype.kind not in "iu"
            or cold.min() < 0
            or cold.max() >= n
            or len(np.unique(cold)) != len(cold)
        ):
            raise ValueError(f"Invalid {part}_cold")
        panel = np.concatenate((split[f"{part}_pos"], split[f"{part}_neg"]))
        if (
            np.intersect1d(seen, cold).size
            or not (np.isin(panel, cold).sum(1) == 1).all()
            or not (np.isin(panel, seen).sum(1) == 1).all()
        ):
            raise ValueError(f"Invalid endpoint visibility in {part}")
        cold_sets.append(cold)
    if np.intersect1d(*cold_sets).size:
        raise ValueError("Validation and test cold gene sets overlap")


def metadata(split, symbols, fold, protocol):
    keys = [f"{p}_{k}" for p in ("train", "val", "test") for k in ("pos", "neg")]
    keys.extend(("val_cold", "test_cold"))
    return dict(
        fold=fold,
        protocol=protocol,
        gene_digest=digest([symbols]),
        split_digest=digest(split[k].astype("<i8") for k in keys),
    )


def check_checkpoint(checkpoint, split, fold, protocol=None):
    symbols = checkpoint["symbols"]
    validate(split, symbols)
    if "split_digest" not in checkpoint:
        warnings.warn(
            "Legacy checkpoint: split identity cannot be verified.", stacklevel=2
        )
        return
    expected = metadata(split, symbols, fold, protocol or str(checkpoint["protocol"]))
    for key, value in expected.items():
        if np.asarray(checkpoint[key]).item() != value:
            raise ValueError(f"Checkpoint mismatch: {key}")
