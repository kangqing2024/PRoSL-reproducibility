"""Generate synthetic inputs for a CPU smoke test; no biological observations."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(19)
    n = 120
    edges = np.array(list(combinations(range(n), 2)))

    def pick(size):
        return edges[rng.choice(len(edges), size, replace=False)]

    np.savez(
        folder / "graphs.npz", symbols=[f"G{i}" for i in range(n)], bp=pick(400), cc=pick(400)
    )
    np.savez(folder / "ppi.npz", biogrid=pick(500))
    sparse.save_npz(
        folder / "modules.npz", sparse.csr_matrix((rng.random((n, 24)) < 0.2).astype(np.float32))
    )
    train = edges[edges[:, 1] < 100]
    train = train[rng.permutation(len(train))[:600]]
    split = {"fold1_train_pos": train[:150], "fold1_train_neg": train[150:]}
    for part, cold in (("val", np.arange(100, 110)), ("test", np.arange(110, 120))):
        panel = np.array([(q, p) for q in cold for p in rng.choice(100, 20, replace=False)])
        panel = panel[rng.permutation(len(panel))]
        split.update(
            {
                f"fold1_{part}_pos": panel[:50],
                f"fold1_{part}_neg": panel[50:],
                f"fold1_{part}_cold": cold,
            }
        )
    np.savez(folder / "splits.npz", **split)


if __name__ == "__main__":
    main()
