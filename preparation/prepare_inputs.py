"""Rebuild the benchmark inputs from the pinned source files in sources.json."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from prosl.protocol import digest

PERTURBATION = {"GenomeRNAi", "CRISPR/CRISPRi", "RNAi Screen"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pairs(values):
    return np.asarray(sorted(values), dtype=np.int32).reshape(-1, 2)


def hgnc_mapping(path):
    approved = {}
    alternate = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["status"] != "Approved":
                continue
            identifier = int(row["entrez_id"]) if row["entrez_id"].isdigit() else -1
            approved[row["symbol"]] = identifier
            for field in ("alias_symbol", "prev_symbol"):
                for symbol in row[field].split("|"):
                    if symbol:
                        alternate[symbol].add((row["symbol"], identifier))
    aliases = {
        name: next(iter(matches))[1]
        for name, matches in alternate.items()
        if len(matches) == 1
    }
    return approved, aliases


def gene_universe(path, approved, aliases):
    symbols = np.asarray(path.read_text(encoding="utf-8-sig").splitlines())
    if len(symbols) != 6375 or len(set(symbols)) != len(symbols):
        raise ValueError("Expected the 6,375 unique SLMGAE genes in original order")
    groups = defaultdict(list)
    for i, symbol in enumerate(symbols):
        identifier = approved.get(symbol, aliases.get(symbol, -1))
        if identifier > 0:
            groups[identifier].append(i)
    entrez = np.full(len(symbols), -1, dtype=np.int64)
    collisions = []
    for identifier, rows in groups.items():
        exact = [i for i in rows if approved.get(symbols[i]) == identifier]
        if len(rows) == 1:
            entrez[rows[0]] = identifier
        elif len(exact) == 1:
            entrez[exact[0]] = identifier
        if len(rows) > 1:
            collisions.append(
                dict(entrez=identifier, original_symbols=symbols[rows].tolist())
            )
    return symbols, entrez, collisions


def sl_pairs(path, index, approved, aliases):
    known, positive = set(), set()
    source_counts, positive_sources = Counter(), Counter()
    identity_conflicts = 0
    mapped_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            source = row["SL.source"]
            source_counts[source] += 1
            endpoints = []
            for side in ("a", "b"):
                reported = row[f"gene_{side}.identifier"]
                reported = int(reported) if reported.isdigit() else -1
                symbol = row[f"gene_{side}.name"]
                resolved = approved.get(symbol, aliases.get(symbol, -1))
                if reported in index and resolved > 0 and reported != resolved:
                    identity_conflicts += 1
                endpoints.append(index.get(reported, index.get(resolved, -1)))
            a, b = endpoints
            if min(a, b) < 0 or a == b:
                continue
            mapped_rows += 1
            pair = (min(a, b), max(a, b))
            known.add(pair)
            if PERTURBATION.intersection(re.split(r"[;|]", source)):
                positive.add(pair)
                positive_sources[source] += 1
    return (
        pairs(positive),
        pairs(known),
        dict(
            raw_source_counts=dict(source_counts),
            mapped_nonself_rows=mapped_rows,
            eligible_perturbation_rows=dict(positive_sources),
            identity_conflicts=identity_conflicts,
        ),
    )


def go_pairs(path, size):
    # Match author load_dense_feature: row i takes fields i onward, placing the
    # first at column i+1, and mirrors the strict upper triangle.
    values = np.zeros((size, size), dtype=np.float64)
    line_count = 0
    with path.open(encoding="utf-8", newline=None) as stream:
        for i, line in enumerate(stream):
            fields = line.rstrip("\n").split("\t")
            stop = fields.index("", i) if "" in fields[i:] else len(fields)
            last = i + 1 + max(0, stop - i)
            if i >= size or last > size:
                raise ValueError(f"Invalid GO row {i + 1} in {path.name}")
            if stop > i:
                values[i, i + 1 : last] = fields[i:stop]
                values[i + 1 : last, i] = values[i, i + 1 : last]
            line_count += 1
    if line_count < size - 1 or not np.isfinite(values).all():
        raise ValueError(
            f"Incomplete or nonfinite GO matrix: {path.name}, {line_count} lines"
        )
    # Use the same NumPy argsort and tie order as author build_KNN_mateix.
    rows = np.repeat(np.arange(size, dtype=np.int32), 45)
    cols = np.concatenate([np.argsort(row)[::-1][:45] for row in values])
    knn = sparse.csr_matrix((values[rows, cols], (rows, cols)), shape=values.shape)
    upper = sparse.triu(knn + knn.T, k=1, format="coo")
    positive = upper.data > 0
    return pairs(zip(upper.row[positive], upper.col[positive])), line_count


def physical_edges(path, index):
    edges = set()
    with ZipFile(path) as archive:
        name = next(
            n
            for n in archive.namelist()
            if n.endswith("BIOGRID-ORGANISM-Homo_sapiens-4.4.223.tab3.txt")
        )
        with archive.open(name) as stream, io.TextIOWrapper(
            stream, encoding="utf-8-sig"
        ) as text:
            rows = csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in rows:
                if (
                    row["Experimental System Type"] != "physical"
                    or row["Experimental System"]
                    in {"Affinity Capture-RNA", "Protein-RNA", "RNA-RNA"}
                    or any(
                        row[f"Organism ID Interactor {side}"] != "9606"
                        for side in ("A", "B")
                    )
                ):
                    continue
                a, b = (
                    index.get(row[f"Entrez Gene Interactor {s}"]) for s in ("A", "B")
                )
                if a is not None and b is not None and a != b:
                    edges.add(tuple(sorted((a, b))))
    return pairs(edges)


def membership(raw, symbols):
    ix = {s: i for i, s in enumerate(symbols)}
    lookup, proteins = defaultdict(set), defaultdict(set)
    with (raw / "hgnc_complete_set.txt").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["status"] != "Approved" or row["symbol"] not in ix:
                continue
            i = ix[row["symbol"]]
            for k in ("symbol", "alias_symbol", "prev_symbol"):
                for s in filter(None, row[k].split("|")):
                    lookup[s.upper()].add(i)
            for s in filter(None, row["uniprot_ids"].split("|")):
                proteins[s].add(i)

    def resolve(s, protein=False):
        if not protein and s in ix:
            return ix[s]
        ids = proteins.get(s, set()) if protein else lookup.get(s.upper(), set())
        return next(iter(ids)) if len(ids) == 1 else None

    modules = {}

    def add(key, genes, upper=None):
        members = set(genes) - {None}
        if len(members) >= 2 and (upper is None or len(members) <= upper):
            modules[key] = tuple(sorted(members))

    with ZipFile(raw / "ReactomePathways.gmt.zip") as archive:
        for line in (
            archive.read("ReactomePathways.gmt").decode("utf-8-sig").splitlines()
        ):
            t = line.split("\t")
            if len(t) >= 3 and t[1].startswith("R-HSA-"):
                add(t[1], map(resolve, t[2:]), 300)
    with (raw / "corum_humanComplexes.txt").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["organism"] == "Human":
                add(
                    "CORUM:" + row["complex_id"],
                    (resolve(s, True) for s in row["subunits_uniprot_id"].split(";")),
                )
    with (raw / "9606.tsv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["Taxonomy identifier"] == "9606":
                matches = (
                    re.match(r"([^()]+)\(([^()]+)\)", s)
                    for s in row["Expanded participant list"].split("|")
                )
                add(row["#Complex ac"], (resolve(m[1], True) for m in matches if m))
    genes, terms = [], []
    unique = dict.fromkeys(modules.values())
    for j, members in enumerate(unique):
        genes.extend(members)
        terms.extend([j] * len(members))
    return sparse.csr_matrix(
        (np.ones(len(genes), np.float32), (genes, terms)), shape=(len(ix), len(unique))
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    raw, out = args.raw, args.output
    for name, item in json.loads(
        (Path(__file__).resolve().parents[1] / "manifests" / "sources.json").read_text()
    ).items():
        if sha256(raw / name) != item["sha256"]:
            raise ValueError(f"Source checksum mismatch: {name}")
    approved, aliases = hgnc_mapping(raw / "hgnc_complete_set_2026-09-28.tsv")
    symbols, entrez, _ = gene_universe(
        raw / "List_Proteins_in_SL.txt", approved, aliases
    )
    index = {int(g): i for i, g in enumerate(entrez) if g > 0}
    positive, known, _ = sl_pairs(raw / "Human_SL.csv", index, approved, aliases)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "graphs.npz",
        symbols=symbols,
        entrez=entrez,
        positives=positive,
        known=known,
        bp=go_pairs(raw / "Human_GOsim.txt", len(symbols))[0],
        cc=go_pairs(raw / "Human_GOsim_CC.txt", len(symbols))[0],
    )
    physical = physical_edges(
        raw / "BIOGRID-ORGANISM-4.4.223.tab3.zip", {str(g): i for g, i in index.items()}
    )
    np.savez_compressed(out / "ppi.npz", biogrid=physical)
    matrix = membership(raw, symbols)
    matrix.sort_indices()
    sparse.save_npz(out / "modules.npz", matrix)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "manifests" / "benchmark_fingerprints.json").read_text()
    )["arrays"]
    with np.load(out / "graphs.npz") as archive:
        actual = {k: digest([archive[k]]) for k in archive}
    actual.update(
        biogrid=digest([physical]),
        membership=digest([matrix.indptr, matrix.indices, matrix.data]),
    )
    if actual != expected:
        raise ValueError(
            f"Benchmark array mismatch: {[k for k in expected if actual.get(k)!=expected[k]]}"
        )


if __name__ == "__main__":
    main()
