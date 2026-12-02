"""Train/test folds where no test genome is close to any training genome.

    python src/21_gtdb_splits.py

The PI's suggestion (2026-12-01): split by a quantitative distance so the
test set shares no close relative with the training set. Uses the GTDB
tree distances from 20.

For each threshold t, genomes are joined into clusters by single linkage:
two genomes within t of each other are always in the same cluster, so any
two genomes in DIFFERENT clusters are more than t apart. Whole clusters are
then dealt into 5 folds (largest first, each into the currently smallest
fold), so every test genome is more than t from every training genome.
The script checks that guarantee for every fold.

Thresholds (patristic distance on the GTDB bac120/ar53 trees; medians in
our data: same genus 0.06, same family 0.16, same order 0.33, same class
0.64). Fixed from cluster sizes alone, before any model was run: above
0.40 the largest single-linkage cluster holds over a third of the genomes
and 5 balanced folds are no longer possible (at 1.0, 98% chain into one).
  d005 ~ genus   d015 ~ family   d025   d040 ~ beyond order

The 78 genomes GTDB could not place get no fold and are left out of
everything built on these splits.

Writes results/splits_gtdb.csv: bacdive_id, accession, the BacDive/NCBI
ranks from results/splits_amr.csv (for the taxonomy baseline), and per
threshold cluster_<t> and fold_<t>.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

THRESHOLDS = {"d005": 0.05, "d015": 0.15, "d025": 0.25, "d040": 0.40}
N_FOLDS = 5


def deal(cluster: np.ndarray) -> np.ndarray:
    """Whole clusters -> folds, largest first into the smallest fold."""
    ids, sizes = np.unique(cluster, return_counts=True)
    fold_of, load = {}, np.zeros(N_FOLDS, int)
    for c in ids[np.lexsort((ids, -sizes))]:
        f = int(np.argmin(load))
        fold_of[c] = f
        load[f] += sizes[ids == c][0]
    return np.array([fold_of[c] for c in cluster])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", default="data/gtdb_distance.npz")
    ap.add_argument("--taxonomy", default="results/splits_amr.csv",
                    help="table with bacdive_id, accession and the ranks")
    ap.add_argument("--labels", default="data/dataset_antibiotic.parquet")
    ap.add_argument("--out", default="results/splits_gtdb.csv")
    args = ap.parse_args()
    z = np.load(args.distance, allow_pickle=True)
    placed = z["gtdb_leaf"] != ""
    acc = z["accession"][placed]
    D = z["D"][np.ix_(placed, placed)].astype(np.float64)
    D[~np.isfinite(D)] = 10.0                          # bacteria vs archaea
    Z = linkage(squareform(D, checks=False), method="single")
    print(f"{placed.sum():,} genomes placed in GTDB ({(~placed).sum()} left out)")

    out = pd.DataFrame({"accession": acc})
    print(f"\n{'split':6s} {'t':>5s} {'clusters':>9s} {'largest':>8s}  fold sizes      "
          f"min test-train distance")
    for name, t in THRESHOLDS.items():
        cl = fcluster(Z, t, criterion="distance")
        fold = deal(cl)
        sizes = np.bincount(fold, minlength=N_FOLDS)
        # the guarantee: every test genome is more than t from every training one
        worst = min(D[np.ix_(fold == k, fold != k)].min() for k in range(N_FOLDS))
        assert worst > t, f"{name}: a test genome is {worst:.3f} from training"
        print(f"{name:6s} {t:5.2f} {len(np.unique(cl)):9,} "
              f"{np.bincount(cl).max() / len(cl):8.0%}  {sizes}  {worst:.3f}")
        out[f"cluster_{name}"] = cl
        out[f"fold_{name}"] = fold

    splits = pd.read_csv(args.taxonomy)
    ranks = ["phylum", "class", "order", "family", "genus"]
    res = splits[["bacdive_id", "accession", *ranks]].merge(out, on="accession")
    res.to_csv(args.out, index=False, lineterminator="\n")
    print(f"\nwrote {args.out} ({len(res):,} strains)")

    labels = pd.read_parquet(args.labels)
    d = labels.merge(res[["bacdive_id", *[f"fold_{n}" for n in THRESHOLDS]]],
                     on="bacdive_id")
    print("\nfolds with no resistant or no sensitive strain for a drug "
          "(MCC is undefined there):")
    for n in THRESHOLDS:
        g = d.groupby(["analyte_norm", f"fold_{n}"]).label.agg(["sum", "size"])
        bad = g[(g["sum"] == 0) | (g["sum"] == g["size"])]
        print(f"  {n}: {len(bad)} of {len(g)} drug-folds")


if __name__ == "__main__":
    main()
