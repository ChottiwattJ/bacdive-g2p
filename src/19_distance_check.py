"""Does the genome model hold up where taxonomy fails? MCC by distance.

    python src/19_distance_check.py

A quick test of the PI's suggestion (2026-12-01) that deeper, distance-
based splits might separate the genome model from the taxonomy baseline.
No retraining: every prediction here is an existing out-of-fold
prediction (09, 16), so each test strain was predicted by a model that
never saw its fold. For each one we add how close the NEAREST training
genome was, then score the models within distance bins.

Distance = Pfam-content similarity (Jaccard over the 15,252 families the
models use), to the closest strain of the training folds that was tested
on the same drug. Crude: it measures shared gene content, not ancestry
(a phylogeny, e.g. GTDB, would be the proper version), but it costs
nothing and tracks relatedness.

Models compared (all on the same strains and folds):
- taxonomy   majority vote of the closest training relatives (09). NOTE:
             only this one of the three taxonomy references kept per-strain
             predictions, so it is weaker than the "best of three" bar used
             in the main results.
- knn        majority lab result of the 10 most similar training genomes
             (by the same Jaccard; ties -> the training majority). The
             distance-based relative baseline: stays meaningful at any
             distance, unlike taxonomy, which drops to "overall majority"
             once no rank is shared.
- logreg     Pfam logistic regression (09)
- network    Pfam multi-task network, 63 drugs (16 --all-drugs 30), P > 0.5

Bins: all three splits pooled (each prediction paired with the distance
to its own training set), cut at fixed similarity thresholds. MCC is
computed per drug within a bin, then averaged over drugs, weighted by
the drug's number of strains in the bin; bins with too few strains of
both classes for a drug skip that drug.

Writes results/distance_check.csv (one row per bin and model).
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
base = importlib.import_module("09_baseline_pfam")

MIN_FAMILY_FRAC = 0.01                     # as in 09
K = 10
EDGES = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
SPLITS = ["random", "genus", "family"]


def mcc(y, p):
    tp = float(((y == 1) & (p == 1)).sum()); tn = float(((y == 0) & (p == 0)).sum())
    fp = float(((y == 0) & (p == 1)).sum()); fn = float(((y == 1) & (p == 0)).sum())
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def main():
    m = np.load("data/pfam_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    X = present[:, (freq >= MIN_FAMILY_FRAC) & (freq < 1)].astype(np.float32)
    row_of = {a: i for i, a in enumerate(m["accession"])}
    inter = X @ X.T
    size = X.sum(1)
    J = inter / np.maximum(size[:, None] + size[None, :] - inter, 1)
    print(f"Jaccard similarity of {len(X):,} genomes over {X.shape[1]:,} families")

    splits = pd.read_csv("results/splits_amr.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels[["bacdive_id", "accession", "analyte_norm", "label"]].merge(
        splits[["bacdive_id", *base.TAX_RANKS, *[f"fold_{s}" for s in SPLITS]]],
        on="bacdive_id")
    data = data[data.accession.isin(row_of)]

    rows = []
    for drug, dd in data.groupby("analyte_norm"):
        r = dd.accession.map(row_of).to_numpy()
        y = dd.label.to_numpy().astype(int)
        T = pd.get_dummies(dd[base.TAX_RANKS].astype(str)).to_numpy(np.float32)
        for split in SPLITS:
            fold = dd[f"fold_{split}"].to_numpy()
            for k in np.unique(fold):
                te, tr = fold == k, fold != k
                S = J[np.ix_(r[te], r[tr])]
                near = S.max(1)
                top = np.argsort(-S, axis=1)[:, :K]
                votes = y[tr][top].mean(1)
                knn = np.where(votes == 0.5, int(y[tr].mean() >= 0.5), votes > 0.5)
                # the two trained taxonomy references of 12, same settings
                tax_pred = {}
                for name, model in base.make_models().items():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model.fit(T[tr], y[tr])
                    tax_pred[f"tax_{name}"] = model.predict(T[te]).astype(int)
                rows.append(pd.DataFrame({
                    "bacdive_id": dd.bacdive_id.to_numpy()[te], "drug": drug,
                    "split": split, "label": y[te], "nearest": near,
                    "knn": knn.astype(int), **tax_pred}))
        print(f"  {drug[:30]:30s} done", flush=True)
    d = pd.concat(rows, ignore_index=True)

    oof = pd.read_parquet("data/oof_pfam_amr.parquet")
    for name in ["taxonomy", "logreg"]:
        d = d.merge(oof[oof.model == name][["bacdive_id", "drug", "split", "pred"]]
                    .rename(columns={"pred": name}), on=["bacdive_id", "drug", "split"])
    net = pd.read_parquet("data/oof_mtl_all_pfam_amr_all30.parquet")
    net["network"] = (net.prob > 0.5).astype(int)
    d = d.merge(net[["bacdive_id", "drug", "split", "network"]],
                on=["bacdive_id", "drug", "split"])
    models = ["taxonomy", "tax_logreg", "tax_forest", "knn", "logreg", "network"]
    print(f"{len(d):,} out-of-fold predictions matched for all four models")

    print("\nnearest training genome similarity, by split (median, 10th-90th pct):")
    for s in SPLITS:
        v = d[d.split == s].nearest
        print(f"  {s:7s} {v.median():.2f}  ({v.quantile(.1):.2f}-{v.quantile(.9):.2f})")

    d["bin"] = pd.cut(d.nearest, EDGES, right=False,
                      labels=[f"{a:.1f}-{min(b, 1):.1f}" for a, b in zip(EDGES, EDGES[1:])])
    out = []
    for b, g in d.groupby("bin", observed=True):
        rec = {"bin": b, "n": len(g),
               "random": int((g.split == "random").sum()),
               "genus": int((g.split == "genus").sum()),
               "family": int((g.split == "family").sum())}
        for mdl in models:
            scores, weights = [], []
            for _, gd in g.groupby("drug"):
                if gd.label.nunique() < 2 or len(gd) < 10:
                    continue
                scores.append(mcc(gd.label.to_numpy(), gd[mdl].to_numpy()))
                weights.append(len(gd))
            rec[mdl] = np.average(scores, weights=weights) if scores else np.nan
        # strict bar, as in the main results: the best taxonomy reference
        # in THIS bin (picked after seeing the scores, so optimistic)
        rec["best_tax"] = max(rec["taxonomy"], rec["tax_logreg"], rec["tax_forest"])
        rec["network_minus_best_tax"] = rec["network"] - rec["best_tax"]
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv("results/distance_check.csv", index=False, float_format="%.3f",
               lineterminator="\n")
    print("\nMCC by similarity of the nearest training genome (all splits pooled):")
    print(res.round(2).to_string(index=False))
    print("\nwrote results/distance_check.csv")


if __name__ == "__main__":
    main()
