"""Per-drug baseline models on Pfam presence/absence, under all three splits.

    python src/09_baseline_pfam.py
    python src/09_baseline_pfam.py --exclude-score-zero   # sensitivity check
    python src/09_baseline_pfam.py --features esm_k20000  # ESM clusters (14)

Inputs: data/pfam_matrix.npz (07), results/splits_amr.csv (08),
data/dataset_antibiotic.parquet (04). With --features NAME the feature
table is data/NAME_matrix.npz instead (same layout; e.g. ESM-2 protein
clusters from 14), run through exactly the same filter, models and folds,
and outputs are named with NAME instead of "pfam".

Features: presence (copy number > 0) of Pfam families found in at least
MIN_FAMILY_FRAC of the AMR genomes and not in all of them. The filter uses
no labels, so applying it to all genomes before splitting leaks nothing.

Models, fixed settings (no tuning, so no nested CV is needed):
- taxonomy:  majority label of the closest training relatives: same genus,
             else family, order, class, phylum, else all training strains.
             Uses no genome at all; it shows how much "prediction" is just
             relatedness, including broad groups such as phylum.
- logreg:    L2 logistic regression, C=0.1, balanced class weights.
- forest:    random forest, 500 trees, balanced class weights.
- logreg+tax, forest+tax: the same models given Pfam presence plus the
             strain's taxonomy (one-hot genus, family, order, class,
             phylum). Asks whether Pfam adds anything on top of taxonomy,
             rather than whether it can replace it.

Metrics (never plain accuracy): MCC and balanced accuracy on the
out-of-fold predictions of all 5 folds together, plus the per-fold MCC
mean and SD to show the spread. Models are compared with the taxonomy
reference fold by fold (paired), because fold-to-fold spread is large.

Writes results/baseline_pfam_amr[_noscore0].csv (summary),
results/baseline_pfam_amr[_noscore0]_folds.csv (MCC per fold), and the
out-of-fold predictions to data/oof_pfam_amr[_noscore0].parquet.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

MIN_FAMILY_FRAC = 0.01
SPLITS = ["fold_random", "fold_genus", "fold_family"]
TAX_RANKS = ["genus", "family", "order", "class", "phylum"]   # closest first
MODELS = ["taxonomy", "logreg", "forest", "logreg+tax", "forest+tax"]


def taxonomy_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Majority label of the closest training relatives, no genome used.

    Tries genus, then family, order, class, phylum (a rank is skipped if
    no training strain shares it, or if its vote is tied), then all
    training strains. Under the family split this still sees the test
    strain's order / class / phylum, so it is the fair reference for
    "does Pfam know more than broad taxonomy?".
    """
    overall = train.label.mean() >= 0.5
    votes = [train.groupby(r).label.mean() for r in TAX_RANKS]
    out = []
    for ranks in test[TAX_RANKS].itertuples(index=False):
        for name, vote in zip(ranks, votes):
            if name in vote.index and vote[name] != 0.5:
                out.append(vote[name] > 0.5)
                break
        else:
            out.append(overall)
    return np.array(out)


def make_models():
    return {
        "logreg": LogisticRegression(C=0.1, class_weight="balanced",
                                     solver="liblinear", max_iter=2000),
        "forest": RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                         class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exclude-score-zero", action="store_true",
                    help="drop strains whose chosen genome has BacDive score 0")
    ap.add_argument("--features", default="pfam",
                    help="feature table data/<name>_matrix.npz (default pfam)")
    args = ap.parse_args()
    tag = "_noscore0" if args.exclude_score_zero else ""
    tag = f"{args.features}_amr{tag}"

    m = np.load(f"data/{args.features}_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    keep = (freq >= MIN_FAMILY_FRAC) & (freq < 1)
    X_all = present[:, keep].astype(np.float32)
    row_of = {a: i for i, a in enumerate(m["accession"])}
    print(f"features: {keep.sum():,} of {len(keep):,} families "
          f"(in >= {MIN_FAMILY_FRAC:.0%} of genomes, not in all)")

    splits = pd.read_csv("results/splits_amr.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    # taxonomy comes from the splits table (one cleaned placement per genus)
    data = labels.drop(columns=["genus", "family"]).merge(
        splits[["bacdive_id", *TAX_RANKS, *SPLITS]], on="bacdive_id")
    data = data[data.accession.isin(row_of)]
    if args.exclude_score_zero:
        before = len(data)
        data = data[data.genome_score > 0]
        print(f"excluding score-0 genomes: {before - len(data)} labels dropped")

    results, oof_rows, fold_rows = [], [], []
    t0 = time.time()
    for drug, dd in data.groupby("analyte_norm"):
        dd = dd.reset_index(drop=True)
        X = X_all[dd.accession.map(row_of).to_numpy()]
        # one-hot taxonomy uses no labels, so building it on all rows is safe;
        # a rank value seen only in the test fold just gets no weight
        T = pd.get_dummies(dd[TAX_RANKS].astype(str)).to_numpy(np.float32)
        feats = {"": X, "+tax": np.hstack([X, T])}
        y = dd.label.to_numpy().astype(int)
        for split in SPLITS:
            preds = {name: np.zeros(len(dd), dtype=int) for name in MODELS}
            fold_mcc = {name: [] for name in preds}
            for k in sorted(dd[split].unique()):
                te = (dd[split] == k).to_numpy()
                tr = ~te
                preds["taxonomy"][te] = taxonomy_predict(dd[tr], dd[te])
                for suffix, F in feats.items():
                    for name, model in make_models().items():
                        model.fit(F[tr], y[tr])
                        preds[name + suffix][te] = model.predict(F[te])
                for name in preds:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        v = matthews_corrcoef(y[te], preds[name][te])
                    fold_mcc[name].append(v)
                    fold_rows.append({"drug": drug, "split": split.removeprefix("fold_"),
                                      "model": name, "fold": int(k), "mcc": v})
            for name, p in preds.items():
                results.append({
                    "drug": drug, "split": split.removeprefix("fold_"),
                    "model": name, "n": len(y), "n_resistant": int(y.sum()),
                    "mcc": matthews_corrcoef(y, p),
                    "balanced_acc": balanced_accuracy_score(y, p),
                    "mcc_fold_mean": np.mean(fold_mcc[name]),
                    "mcc_fold_sd": np.std(fold_mcc[name], ddof=1)})
                oof_rows.append(pd.DataFrame({
                    "bacdive_id": dd.bacdive_id, "drug": drug,
                    "split": split.removeprefix("fold_"), "model": name,
                    "label": y, "pred": p}))
        print(f"  {drug[:30]:30s} n={len(y):>5}  done ({time.time() - t0:.0f} s)",
              flush=True)

    res = pd.DataFrame(results)
    res.to_csv(f"results/baseline_{tag}.csv", index=False,
               float_format="%.3f", lineterminator="\n")
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(f"results/baseline_{tag}_folds.csv", index=False,
                 float_format="%.3f", lineterminator="\n")
    pd.concat(oof_rows).to_parquet(f"data/oof_{tag}.parquet", index=False)

    short = res.assign(drug=res.drug.str.slice(0, 15))
    for split in ["random", "genus", "family"]:
        t = (short[short.split == split]
             .pivot_table(index="drug", columns="model", values="mcc")[MODELS])
        print(f"\nMCC, {split} split (out-of-fold, all 5 folds):\n"
              + t.round(2).to_string())

    # paired, fold by fold: model minus taxonomy
    f = folds.pivot_table(index=["split", "drug", "fold"], columns="model",
                          values="mcc")
    for split in ["genus", "family"]:
        g = f.loc[split]
        out = {}
        for name in MODELS[1:]:
            d = (g[name] - g["taxonomy"]).groupby(level="drug")
            out[(name, "diff")] = d.mean().round(2)
            out[(name, "won")] = d.apply(lambda v: f"{(v > 0).sum()}/{len(v)}")
        print(f"\n{split} split, model minus taxonomy per fold "
              f"(mean difference, folds won):\n"
              + pd.DataFrame(out).rename(index=lambda i: i[:15]).to_string())
    print(f"\nwrote results/baseline_{tag}.csv and ..._folds.csv")


if __name__ == "__main__":
    main()
