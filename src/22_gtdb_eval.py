"""Genome models vs relatedness baselines on the GTDB distance splits (21).

    python src/22_gtdb_eval.py

The full version of the PI's suggestion (2026-12-01). At each threshold
t (0.05, 0.15, 0.25, 0.40 on the GTDB tree), every test genome is more
than t from every training genome. Does the genome model hold up as t
grows, while relatedness-based predictions fall away?

Models, all on the same strains and folds (settings as in 09/12/16):
- taxonomy     majority vote of the closest training relatives (09)
- tax_logreg   logistic regression on one-hot BacDive ranks (12)
- tax_forest   random forest on the same (12)
- tree_knn     majority lab result of the 10 training genomes nearest on
               the GTDB tree (ties -> training majority): relatedness
               measured by phylogeny instead of names
- pfam_logreg  logistic regression on Pfam presence (09)
- network      Pfam multi-task network, 63 drugs (16 --all-drugs 30 on these
               splits), P > 0.5
- esm_network  the same network on ESM-2 k=20,000 cluster presence
- pfam_esm     average of the two networks' probabilities, P > 0.5 (what
               predict.py --esm does)
- attn         attention network on every protein's ESM-2 fingerprint, no
               k-means (25), P > 0.5

Scores: per drug, MCC of the out-of-fold predictions (all 5 folds
together), then the plain mean over the 8 drugs. "best_tax" takes, per
drug, the best of the three taxonomy references, picked after seeing the
scores (optimistic for taxonomy, as in the main results). 95% intervals:
cluster bootstrap (1,000 resamples of the threshold's single-linkage
clusters, so related strains move together); the network-minus-best_tax
interval is paired (same resample for both).

Writes
- data/oof_gtdb_eval.parquet       one row per strain, drug, threshold
- results/gtdb_eval.csv            mean MCC and interval per threshold, model
- results/gtdb_eval_drugs.csv      per drug, threshold, model
- results/gtdb_eval_distance.csv   MCC by distance to nearest training genome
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

SPLITS = ["d005", "d015", "d025", "d040"]
T = {"d005": 0.05, "d015": 0.15, "d025": 0.25, "d040": 0.40}
TAX = ["taxonomy", "tax_logreg", "tax_forest"]
MODELS = [*TAX, "tree_knn", "pfam_logreg", "network", "esm_network", "pfam_esm", "attn"]
NETS = ["network", "esm_network", "pfam_esm", "attn"]
K, B = 10, 1000


def mcc_counts(tp, fp, tn, fn):
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den == 0, 0.0, (tp * tn - fp * fn) / np.where(den == 0, 1, den))


def counts(y, p):
    return np.array([((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum(),
                     ((y == 0) & (p == 0)).sum(), ((y == 1) & (p == 0)).sum()])


def main():
    m = np.load("data/pfam_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    X_all = present[:, (freq >= base.MIN_FAMILY_FRAC) & (freq < 1)].astype(np.float32)
    row_of = {a: i for i, a in enumerate(m["accession"])}
    g = np.load("data/gtdb_distance.npz")
    assert (g["accession"] == m["accession"]).all()
    Dg = g["D"]

    splits = pd.read_csv("results/splits_gtdb.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels[["bacdive_id", "accession", "analyte_norm", "label"]].merge(
        splits.drop(columns=["accession"]), on="bacdive_id")
    data = data[data.accession.isin(row_of)]
    key = ["bacdive_id", "drug", "split"]
    net = pd.read_parquet("data/oof_mtl_all_pfam_amr_all30_gtdb.parquet")[[*key, "prob"]].merge(
        pd.read_parquet("data/oof_mtl_all_esm_k20000_amr_all30_gtdb.parquet")[[*key, "prob"]],
        on=key, suffixes=("", "_esm"), validate="one_to_one").merge(
        pd.read_parquet("data/oof_attn_esm_amr_all30_gtdb.parquet")[[*key, "prob"]]
        .rename(columns={"prob": "prob_attn"}), on=key, validate="one_to_one")
    net["network"] = (net.prob > 0.5).astype(int)
    net["esm_network"] = (net.prob_esm > 0.5).astype(int)
    net["pfam_esm"] = ((net.prob + net.prob_esm) / 2 > 0.5).astype(int)
    net["attn"] = (net.prob_attn > 0.5).astype(int)
    net["split"] = net.split.str.replace("fold_", "", regex=False)

    rows = []
    for drug, dd in data.groupby("analyte_norm"):
        dd = dd.reset_index(drop=True)
        r = dd.accession.map(row_of).to_numpy()
        y = dd.label.to_numpy().astype(int)
        X = X_all[r]
        Tx = pd.get_dummies(dd[base.TAX_RANKS].astype(str)).to_numpy(np.float32)
        for s in SPLITS:
            fold = dd[f"fold_{s}"].to_numpy()
            for k in np.unique(fold):
                te, tr = fold == k, fold != k
                pred = {"taxonomy": base.taxonomy_predict(dd[tr], dd[te]).astype(int)}
                for name, model in base.make_models().items():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model.fit(Tx[tr], y[tr])
                    pred[f"tax_{name}"] = model.predict(Tx[te]).astype(int)
                lr = base.make_models()["logreg"]
                lr.fit(X[tr], y[tr])
                pred["pfam_logreg"] = lr.predict(X[te]).astype(int)
                Ds = Dg[np.ix_(r[te], r[tr])]
                near = np.nanmin(Ds, axis=1)
                top = np.argsort(Ds, axis=1)[:, :K]
                votes = y[tr][top].mean(1)
                pred["tree_knn"] = np.where(votes == 0.5, int(y[tr].mean() >= 0.5),
                                            votes > 0.5).astype(int)
                rows.append(pd.DataFrame({
                    "bacdive_id": dd.bacdive_id.to_numpy()[te], "drug": drug, "split": s,
                    "cluster": dd[f"cluster_{s}"].to_numpy()[te], "label": y[te],
                    "nearest": near, **pred}))
        print(f"  {drug[:30]:30s} done", flush=True)
    d = pd.concat(rows, ignore_index=True).merge(
        net[[*key, *NETS]], on=key)
    d.to_parquet("data/oof_gtdb_eval.parquet", index=False)
    drugs = sorted(d.drug.unique())
    print(f"{len(d):,} out-of-fold predictions, all {len(MODELS)} models", flush=True)

    # per drug and threshold
    per = []
    for (s, drug), gd in d.groupby(["split", "drug"]):
        y = gd.label.to_numpy()
        for mdl in MODELS:
            per.append({"split": s, "drug": drug, "model": mdl, "n": len(gd),
                        "mcc": float(mcc_counts(*counts(y, gd[mdl].to_numpy())))})
    per = pd.DataFrame(per)
    piv = per.pivot_table(index=["split", "drug"], columns="model", values="mcc")
    best_ref = piv[TAX].idxmax(axis=1)                 # chosen after seeing scores
    piv["best_tax"] = piv[TAX].max(axis=1)
    piv.round(3).to_csv("results/gtdb_eval_drugs.csv", lineterminator="\n")

    # cluster bootstrap: per cluster, per drug, per model confusion counts
    rng = np.random.default_rng(0)
    summary = []
    cols = MODELS
    for s in SPLITS:
        gs = d[d.split == s]
        cl = np.unique(gs.cluster)
        ci = {c: i for i, c in enumerate(cl)}
        C = np.zeros((len(cl), len(drugs), len(cols), 4))
        for (c, drug), gc in gs.groupby(["cluster", "drug"]):
            y = gc.label.to_numpy()
            for mi, mdl in enumerate(cols):
                C[ci[c], drugs.index(drug), mi] = counts(y, gc[mdl].to_numpy())
        W = np.stack([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))
                      for _ in range(B)])                       # B x clusters
        agg = np.tensordot(W, C, axes=(1, 0))                   # B x drugs x models x 4
        M = mcc_counts(*np.moveaxis(agg, -1, 0))                # B x drugs x models
        full = mcc_counts(*np.moveaxis(C.sum(0), -1, 0))        # drugs x models
        pick = np.array([cols.index(best_ref[(s, dr)]) for dr in drugs])
        best_b = M[:, np.arange(len(drugs)), pick].mean(1)
        best_full = full[np.arange(len(drugs)), pick].mean()
        for mi, mdl in enumerate(cols):
            v = M[:, :, mi].mean(1)
            summary.append({"split": s, "t": T[s], "model": mdl,
                            "mcc": full[:, mi].mean(),
                            "lo": np.quantile(v, .025), "hi": np.quantile(v, .975)})
        summary.append({"split": s, "t": T[s], "model": "best_tax", "mcc": best_full,
                        "lo": np.quantile(best_b, .025), "hi": np.quantile(best_b, .975)})
        for mdl in NETS:
            diff = M[:, :, cols.index(mdl)].mean(1) - best_b
            summary.append({"split": s, "t": T[s], "model": f"{mdl}_minus_best_tax",
                            "mcc": full[:, cols.index(mdl)].mean() - best_full,
                            "lo": np.quantile(diff, .025), "hi": np.quantile(diff, .975)})
    summ = pd.DataFrame(summary)
    summ.to_csv("results/gtdb_eval.csv", index=False, float_format="%.4f",
                lineterminator="\n")

    show = summ.assign(cell=summ.apply(
        lambda r: f"{r.mcc:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]"
        if r.model.endswith("_minus_best_tax") else f"{r.mcc:.2f} [{r.lo:.2f},{r.hi:.2f}]",
        axis=1))
    order = [*MODELS, "best_tax", *[f"{m}_minus_best_tax" for m in NETS]]
    tab = show.pivot(index="model", columns="split", values="cell").reindex(order)[SPLITS]
    tab.columns = [f"t>{T[s]:.2f}" for s in SPLITS]
    print("\nmean MCC over the 8 drugs [95% cluster-bootstrap interval]; every test "
          "genome is more than t from all training genomes on the GTDB tree:\n")
    print(tab.to_string())

    print("\nper drug: networks vs best taxonomy reference (diff = Pfam network, diff_attn = attention)")
    pd_ = piv[["best_tax", "network", "attn"]].round(2)
    pd_["diff"] = (piv.network - piv.best_tax).round(2)
    pd_["diff_attn"] = (piv.attn - piv.best_tax).round(2)
    w = pd_.unstack("split").swaplevel(axis=1)[SPLITS]
    w.index = [i[:15] for i in w.index]
    print(w.to_string())

    # MCC by distance to the nearest training genome (all thresholds pooled)
    edges = [0, 0.15, 0.25, 0.4, 0.6, 0.9, 10]
    d["bin"] = pd.cut(d.nearest, edges, right=False)
    curve = []
    for b, gb in d.groupby("bin", observed=True):
        rec = {"nearest": str(b), "n": len(gb)}
        for mdl in [*MODELS]:
            sc, wt = [], []
            for _, gd in gb.groupby("drug"):
                if gd.label.nunique() == 2 and len(gd) >= 10:
                    sc.append(float(mcc_counts(*counts(gd.label.to_numpy(),
                                                       gd[mdl].to_numpy()))))
                    wt.append(len(gd))
            rec[mdl] = np.average(sc, weights=wt) if sc else np.nan
        rec["best_tax"] = max(rec[t] for t in TAX)
        curve.append(rec)
    curve = pd.DataFrame(curve)
    curve.to_csv("results/gtdb_eval_distance.csv", index=False, float_format="%.3f",
                 lineterminator="\n")
    print("\nMCC by GTDB distance to the nearest training genome (thresholds pooled):")
    print(curve.round(2).to_string(index=False))
    print("\nwrote results/gtdb_eval.csv, gtdb_eval_drugs.csv, gtdb_eval_distance.csv")


if __name__ == "__main__":
    main()
