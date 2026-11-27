"""Fit a single-unseen-gene fold and export endpoint embeddings for inference."""

import argparse
from pathlib import Path

import numpy as np
from prosl.protocol import validate, metadata, read_fold
import torch
from scipy import sparse
from sklearn.metrics import average_precision_score as ap
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from prosl.model import fit_fusion, fuse


def tensors(data, device):
    return torch.as_tensor(data, device=device)


def graph_features(edges, n):
    u, v = edges.T
    graph = sparse.csr_matrix(
        (np.ones(2 * len(u), np.float32), (np.r_[u, v], np.r_[v, u])), shape=(n, n)
    )
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1
    return graph, np.diff(graph.indptr)


def load_features(graphs, ppi, membership, device):
    with np.load(graphs) as archive, np.load(ppi) as physical:
        symbols = archive["symbols"].astype(str)
        graph, degree = graph_features(physical["biogrid"], len(symbols))
        degrees = [degree] + [
            graph_features(archive[k], len(symbols))[1] for k in ("bp", "cc")
        ]
    scale = sparse.diags((degree.astype(np.float32) + 5) ** -0.5)
    u, singular, _ = randomized_svd(
        (scale @ graph @ scale).tocsr(),
        n_components=96,
        n_iter=5,
        n_oversamples=16,
        random_state=390,
    )
    position = (u * singular).astype(np.float32)
    position[degree == 0] = 0
    position /= np.linalg.norm(position, axis=1, keepdims=True).clip(0.015)
    deg = np.log1p(np.column_stack(degrees)).astype(np.float32)
    matrix = sparse.load_npz(membership).tocsr().astype(np.float32)

    def normalize(m):
        weighted = m @ sparse.diags((1 + np.asarray(m.sum(0)).ravel()) ** -0.25)
        norm = np.asarray(weighted.multiply(weighted).sum(1)).ravel().clip(1e-8)
        return (sparse.diags(1 / np.sqrt(norm)) @ weighted).tocsr()

    weighted = normalize(matrix).tocoo()
    indices = np.stack((weighted.row, weighted.col)).astype(np.int64)
    modules = torch.sparse_coo_tensor(
        indices, weighted.data, weighted.shape, device=device
    ).coalesce()
    matrix.eliminate_zeros()
    matrix.data[:] = 1
    annot = normalize(matrix) @ np.random.default_rng(773).normal(
        size=(matrix.shape[1], 32)
    )
    return (
        symbols,
        modules,
        tensors(annot.astype(np.float32), device),
        tensors(position, device),
        tensors(deg / (1 + deg.std(0)), device),
    )


def pairs(split, part, orient=False):
    pos, neg = (split[f"{part}_{suffix}"] for suffix in ("pos", "neg"))
    p = np.vstack((pos, neg))
    if orient:
        mask = np.isin(p, split[part + "_cold"])
        if not np.all(mask.sum(1) == 1):
            raise ValueError("Each evaluation pair must have one held-out gene")
        p = np.column_stack((p[mask], p[~mask]))
    return p, np.repeat([1, 0], [len(pos), len(neg)])


def messages(edges, annotation):
    n = len(annotation)
    u, v = edges.T
    graph = sparse.csr_matrix(
        (np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n, n)
    )
    count = np.asarray(graph.sum(1)).clip(1)
    values = (graph @ annotation.cpu().numpy()) / count
    return tensors(values.astype(np.float32), annotation.device)


def episodes(p, y, annotation, fold):
    rng = np.random.default_rng(801 + fold)
    colors = rng.permutation(len(annotation)) % 4
    support = rng.random(len(y)) < 0.5
    for color in range(4):
        mask = colors[p] == color
        use = (mask.sum(1) == 1) & ~((y == 1) & support)
        oriented = np.column_stack((p[use][mask[use]], p[use][~mask[use]]))
        yield oriented, y[use], messages(p[(y == 1) & ~mask.any(1)], annotation)


def score(a, b, offset):
    products = a[:, 1:] * b[:, 1:]
    return (
        offset
        + a[:, 0]
        + b[:, 0]
        + (products * products.new_tensor([1] * 16 + [-1] * 16)).sum(1)
    )


class GraphBranch(nn.Module):
    def __init__(self, n, terms):
        super().__init__()
        self.module = nn.Parameter(torch.randn(terms, 33) * 0.03)
        self.identity = nn.Parameter(torch.randn(n, 33) * 0.03)
        # Only the first 96 columns receive PPI coordinates. Keep the original
        # width for seed-compatible initialization and archived score replay.
        self.graph = nn.Linear(288, 33, bias=False)
        self.degree = nn.Linear(3, 33, bias=False)
        nn.init.normal_(self.graph.weight, std=0.03)
        nn.init.zeros_(self.degree.weight)
        self.offset = nn.Parameter(torch.tensor(-1.1))

    def forward(self, position, degrees, modules, seen, branch):
        z = self.identity * seen[:, None] + self.degree(degrees)
        if branch == "module":
            return z + torch.sparse.mm(modules, self.module)
        return z + self.graph(F.pad(position, (0, 192)))


class RoleBranch(nn.Module):
    def __init__(self, terms, shared=False):
        super().__init__()
        self.position = nn.Linear(96, 33)
        self.annotation = nn.Linear(32, 33, bias=False)
        self.message = nn.Linear(32, 33, bias=False)
        self.query = nn.Sequential(nn.Linear(128, 48), nn.Tanh(), nn.Linear(48, 32))
        # Match the RNG state of the original equal-budget role experiment.
        torch.randn(terms, 32)
        self.degree = nn.Linear(3, 33, bias=False)
        self.offset = nn.Parameter(torch.tensor(-1.1))

        self.shared = shared
        if shared:
            self.query = nn.Sequential(
                nn.Linear(161, 40), nn.Tanh(), nn.Linear(40, 32, bias=False)
            )

    def forward(self, pos, deg, annot, msg, query):
        if self.shared:
            support = torch.zeros_like(msg) if query else msg
            h = support[:, :32] + self.query(torch.cat((pos, annot, support), 1))
        else:
            h = self.query(torch.cat((pos, annot), 1)) if query else msg
        return (
            self.position(pos)
            + self.degree(deg)
            + self.annotation(annot)
            + self.message(h)
        )


def query_macro_ap(labels, scores, queries):
    order = np.lexsort((-scores, queries))
    y, s, q = labels[order], scores[order], queries[order]
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    counts = np.diff(np.r_[starts, len(q)])
    positives = np.add.reduceat(y, starts)
    group = np.repeat(np.arange(len(starts)), counts)
    boundaries = np.r_[
        np.flatnonzero((np.diff(q) != 0) | (np.diff(s) != 0)), len(q) - 1
    ]
    cumulative = np.cumsum(y)
    before = np.r_[0, cumulative[starts[1:] - 1]]
    precision = (cumulative[boundaries] - before[group[boundaries]]) / (
        boundaries + 1 - starts[group[boundaries]]
    )
    increments = np.diff(np.r_[0, cumulative[boundaries]])
    totals = np.bincount(
        group[boundaries], weights=increments * precision, minlength=len(counts)
    )
    eligible = (positives > 0) & (positives < counts)
    return np.mean(totals[eligible] / positives[eligible]) if eligible.any() else 0.0


def fit_fold(
    features, split, fold, device, protocol="single-unseen", include_shared=False, degree_fusion=True
):
    symbols, modules, annot, pos, deg = features
    validate(split, symbols)
    p, y = pairs(split, "train")
    val, vy = pairs(split, "val", True)
    seen = np.isin(np.arange(len(symbols)), p)
    if seen[val[:, 0]].any() or not seen[val[:, 1]].all():
        raise ValueError("Validation violates the single-unseen-gene protocol")
    mask = tensors(seen.astype(np.float32), device)
    target = tensors(y.astype(np.float32), device)
    full = messages(split["train_pos"], annot)
    batches = list(episodes(p, y, annot, fold))
    result = {
        "symbols": symbols,
        "seen": seen,
        **metadata(split, symbols, fold, protocol),
    }
    val_scores = []
    if include_shared:
        # The last message coordinate is one iff a support neighbor exists.
        marked = torch.cat((annot, torch.ones_like(annot[:, :1])), dim=1)
        shared_batches = list(episodes(p, y, marked, fold))
        shared_full = messages(split["train_pos"], marked)
    for branch in (
        ("module", "position", "role", "shared")
        if include_shared
        else ("module", "position", "role")
    ):
        role = branch in ("role", "shared")
        seeds = (731, 941) if role else (883, 911)
        ensemble = []
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed + fold)
            rng = np.random.default_rng(seed + fold)
            model = (
                RoleBranch(modules.shape[1], shared=branch == "shared")
                if role
                else GraphBranch(len(symbols), modules.shape[1])
            ).to(device)
            opt = (
                torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.01)
                if role
                else torch.optim.Adam(model.parameters(), lr=0.015)
            )
            best, best_epoch = -1, 0
            best_macro, macro_epoch = -1, 0
            for epoch in range(1, 61 if role else 221):
                if role:
                    for ids, labels, msg in (
                        shared_batches if branch == "shared" else batches
                    ):
                        for index in np.array_split(
                            rng.permutation(len(ids)),
                            max(1, int(np.ceil(len(ids) / 1536))),
                        ):
                            a, b = ids[index].T
                            left = model(pos[a], deg[a], annot[a], msg[a], True)
                            right = model(pos[b], deg[b], annot[b], msg[b], False)
                            loss = F.binary_cross_entropy_with_logits(
                                score(left, right, model.offset),
                                tensors(labels[index].astype(np.float32), device),
                            )
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                else:
                    z = model(pos, deg, modules, mask, branch)
                    a, b = z[p[:, 0]], z[p[:, 1]]
                    loss = F.binary_cross_entropy_with_logits(
                        score(a, b, model.offset), target
                    )
                    loss += 0.006 * (
                        a[:, 1:].square().sum(1).mean()
                        + b[:, 1:].square().sum(1).mean()
                    )
                    loss += 0.005 * (a[:, 0].square().mean() + b[:, 0].square().mean())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    if role:
                        left, right = (
                            model(
                                pos,
                                deg,
                                annot,
                                shared_full if branch == "shared" else full,
                                q,
                            )
                            for q in (True, False)
                        )
                    else:
                        left = right = model(pos, deg, modules, mask, branch)
                    scores = (
                        score(left[val[:, 0]], right[val[:, 1]], model.offset)
                        .cpu()
                        .numpy()
                    )
                    metric = ap(vy, scores)
                    if metric > best + (1e-6 if role else 1e-7):
                        best, best_epoch, best_scores = metric, epoch, scores.copy()
                        prefix = f"{branch}_{i}"
                        for name, value in (
                            ("query", left),
                            ("partner", right),
                            ("offset", model.offset),
                        ):
                            result[prefix + "_" + name] = (
                                value.detach().cpu().numpy().copy()
                            )
                if not role:
                    macro = query_macro_ap(vy, scores, val[:, 0])
                    if macro > best_macro + 1e-7:
                        best_macro, macro_epoch = macro, epoch
                    if epoch >= 50 and epoch - max(best_epoch, macro_epoch) >= 30:
                        break
                if role and epoch >= 18 and epoch - best_epoch >= 9:
                    break
            ensemble.append(best_scores)
        val_scores.append(np.mean(ensemble, axis=0))
    base = val_scores[0]
    for stage, other in enumerate(val_scores[1:3], 1):
        scale, weight = fit_fusion(base, other, vy)
        result[f"scale_{stage}"], result[f"weight_{stage}"] = scale, weight
        base = fuse(base, other, scale, weight)
        if stage == 1 and include_shared:
            result["shared_scale"], result["shared_weight"] = fit_fusion(
                base, val_scores[3], vy
            )
    if degree_fusion:
        degree = np.bincount(split["train_pos"].ravel(), minlength=len(symbols))
        prior = np.log1p(degree[val[:, 1]])
        inputs = np.column_stack((base, prior))
        scale = np.column_stack((inputs.mean(0), inputs.std(0).clip(1e-12)))
        weight = max(
            np.linspace(0, 1, 51),
            key=lambda w: query_macro_ap(vy, fuse(base, prior, scale, w), val[:, 0]),
        )
        result.update(partner_degree=degree, degree_scale=scale, degree_weight=weight)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graphs", "ppi", "membership", "splits", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", default="single-unseen")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    features = load_features(args.graphs, args.ppi, args.membership, args.device)
    split = read_fold(args.splits, args.fold)
    checkpoint = fit_fold(features, split, args.fold, args.device, args.protocol)
    np.savez_compressed(args.output, **checkpoint)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
