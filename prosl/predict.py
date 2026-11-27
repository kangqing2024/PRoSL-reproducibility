"""Rank candidate partners of an unseen query from one fold checkpoint."""

import argparse
import csv
import sys

import numpy as np

from prosl.model import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("query")
    parser.add_argument("partners", nargs="+")
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as checkpoint:
        lookup = {name: i for i, name in enumerate(checkpoint["symbols"])}
        names = list(dict.fromkeys(args.partners))
        try:
            partners = np.array([lookup[name] for name in names])
            queries = np.full(len(names), lookup[args.query])
            scores = predict(checkpoint, queries, partners)
        except (KeyError, ValueError) as error:
            parser.error(str(error))
        writer = csv.writer(sys.stdout)
        writer.writerow(("query", "partner", "score"))
        for i in np.lexsort((partners, -scores)):
            writer.writerow((args.query, names[i], float(scores[i])))


if __name__ == "__main__":
    main()
