"""Build the genome x Pfam-family table from the per-genome scan results.

    python src/07_pfam_matrix.py

Reads every genome in <genomes>/manifest.csv (status ok / fallback) that has
a finished data/pfam_hits/<acc>.tsv.gz, and writes

    data/pfam_counts.parquet   long format, one row per (genome, family)
        bacdive_id, accession (as in the datasets: unversioned GCA),
        genome (versioned GCA actually scanned), pfam, n_proteins
    data/pfam_matrix.npz       the same as a dense matrix, for modelling
        X           uint8, genomes x families: number of proteins carrying
                    the family (copy number, capped at 255);
                    presence/absence is X > 0
        bacdive_id, accession, genome   row labels (same order as X)
        pfam                            column labels (sorted)

Counting rule: a protein counts for a family only if at least one domain
passed Pfam's domain gathering threshold (n_domains >= 1), Pfam's own
convention. Rows with n_domains == 0 are ignored here.

No filtering by genome quality or family frequency: those are modelling
choices, made later and documented there. Rerun after more genomes are
scanned; the output always reflects everything finished so far.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def family_counts(path: Path) -> Counter:
    """Pfam family -> number of proteins with >= 1 included domain."""
    proteins_per_family: dict[str, set] = {}
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["n_domains"]) >= 1:
                proteins_per_family.setdefault(row["pfam"], set()).add(row["protein_id"])
    return Counter({f: len(p) for f, p in proteins_per_family.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--hits", type=Path, default=Path("data/pfam_hits"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    with (args.genomes / "manifest.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] in ("ok", "fallback")]
    rows.sort(key=lambda r: r["requested"])
    have = [r for r in rows if (args.hits / f"{r['used']}.tsv.gz").exists()]
    print(f"{len(rows):,} genomes in manifest | {len(have):,} scanned "
          f"| {len(rows) - len(have):,} not scanned yet (left out)")

    long = []
    for i, r in enumerate(have, 1):
        for fam, n in family_counts(args.hits / f"{r['used']}.tsv.gz").items():
            long.append((int(r["bacdive_id"]), r["requested"], r["used"], fam, n))
        if i % 500 == 0:
            print(f"  {i:,}/{len(have):,}", flush=True)
    df = pd.DataFrame(long, columns=["bacdive_id", "accession", "genome",
                                     "pfam", "n_proteins"])
    df.to_parquet(args.out / "pfam_counts.parquet", index=False)

    pfams = np.array(sorted(df["pfam"].unique()))
    genomes = [r["used"] for r in have]
    row_of = {g: i for i, g in enumerate(genomes)}
    col_of = {p: j for j, p in enumerate(pfams)}
    X = np.zeros((len(genomes), len(pfams)), dtype=np.uint8)
    X[df["genome"].map(row_of).to_numpy(), df["pfam"].map(col_of).to_numpy()] = \
        df["n_proteins"].clip(upper=255).to_numpy()
    np.savez_compressed(
        args.out / "pfam_matrix.npz", X=X, pfam=pfams,
        bacdive_id=np.array([int(r["bacdive_id"]) for r in have]),
        accession=np.array([r["requested"] for r in have]),
        genome=np.array(genomes))

    present = X > 0
    per_genome = present.sum(axis=1)
    per_family = present.sum(axis=0)
    print(f"\nmatrix: {X.shape[0]:,} genomes x {X.shape[1]:,} families "
          f"({present.mean():.1%} filled)")
    print(f"families per genome: median {np.median(per_genome):,.0f} "
          f"(min {per_genome.min():,}, max {per_genome.max():,})")
    print(f"families in only 1 genome: {(per_family == 1).sum():,} | "
          f"in >= 1% of genomes: {(per_family >= 0.01 * len(genomes)).sum():,} | "
          f"in every genome: {(per_family == len(genomes)).sum():,}")
    print(f"multi-copy (some genome has >= 2 proteins): "
          f"{(X.max(axis=0) >= 2).sum():,} families")
    print(f"wrote {args.out / 'pfam_counts.parquet'} and {args.out / 'pfam_matrix.npz'}")


if __name__ == "__main__":
    main()
