"""Single-head control using the same underlying graph and training inputs."""

import numpy as np
from prosl.protocol import validate, read_fold
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from prosl.train import episodes, messages, pairs, score


def fit_control(features, split, fold, device):
    symbols, modules, annotation, position, degree = features
    validate(split, symbols)
    static = torch.cat((position, degree, annotation), dim=1)
    p, y = pairs(split, "train")
    val, labels = pairs(split, "val", True)
    test, _ = pairs(split, "test", True)
    train_sets = list(episodes(p, y, annotation, fold))
    full = messages(split["train_pos"], annotation)
    results = []
    for seed in (731, 941):
        torch.manual_seed(seed + fold)
        rng = np.random.default_rng(seed + fold)
        projection = nn.Linear(static.shape[1] + 32, 33).to(device)
        term_weights = nn.Parameter(
            torch.randn(modules.shape[1], 33, device=device) * 0.03
        )
        identity = nn.Embedding(len(symbols), 33, device=device)
        nn.init.zeros_(identity.weight)
        opt = torch.optim.AdamW(
            [*projection.parameters(), term_weights, identity.weight],
            lr=0.008,
            weight_decay=0.01,
        )

        def logits(ids, msg, terms):
            a, b = ids.T
            left = (
                projection(torch.cat((static[a], torch.zeros_like(msg[a])), 1))
                + terms[a]
            )
            right = (
                projection(torch.cat((static[b], msg[b]), 1)) + terms[b] + identity(b)
            )
            return score(left, right, -1.1)

        best = -1
        for epoch in range(1, 61):
            for ids, truth, msg in train_sets:
                for rows in np.array_split(
                    rng.permutation(len(ids)), max(1, int(np.ceil(len(ids) / 1536)))
                ):
                    idx = torch.as_tensor(ids[rows], device=device)
                    terms = torch.sparse.mm(modules, term_weights)
                    values = logits(idx, msg, terms)
                    loss = F.binary_cross_entropy_with_logits(
                        values, torch.as_tensor(truth[rows], device=device).float()
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                terms = torch.sparse.mm(modules, term_weights)

                def evaluate(panel):
                    return (
                        logits(torch.as_tensor(panel, device=device), full, terms)
                        .cpu()
                        .numpy()
                    )

                metric = average_precision_score(labels, evaluate(val))
                if metric > best + 1e-6:
                    best, best_epoch, selected = metric, epoch, evaluate(test)
            if epoch >= 18 and epoch - best_epoch >= 9:
                break
        results.append(selected)
    return np.mean(results, axis=0)


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    from prosl.train import load_features
    from prosl.evaluate import ranking_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graphs", "ppi", "membership", "splits", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        features = load_features(args.graphs, args.ppi, args.membership, args.device)
        split = read_fold(args.splits, args.fold)
        scores = fit_control(features, split, args.fold, args.device)
    panel, labels = pairs(split, "test", orient=True)
    np.savez_compressed(args.output, pairs=panel, labels=labels, scores=scores)
    metrics = ranking_metrics(labels, scores, *panel.T)
    for name, value in zip(("AP", "AUROC", "macro_AP", "P10", "R10"), metrics):
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
