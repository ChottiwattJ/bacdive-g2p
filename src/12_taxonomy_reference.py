"""Trained taxonomy references, and every genome model compared with them.

    python src/12_taxonomy_reference.py

The majority-vote taxonomy reference in 09/11 can be beaten simply by a
*trained* model on taxonomy, without any genome information. So this fits
the same logreg / forest (09 settings) on one-hot taxonomy alone (genus,
family, order, class, phylum), on the same folds, and compares the Pfam
and gene models with the best of the three taxonomy references in each
fold. Taking the best of three per fold is deliberately strict: it tilts
the comparison against the genome models.

Writes results/baseline_taxonomy_trained_folds.csv (MCC per fold).
Needs the outputs of 09 and 11.
"""
import importlib, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef
sys.path.insert(0, "src")
base = importlib.import_module("09_baseline_pfam")

splits = pd.read_csv("results/splits_amr.csv")
labels = pd.read_parquet("data/dataset_antibiotic.parquet")
data = labels.drop(columns=["genus", "family"]).merge(
    splits[["bacdive_id", *base.TAX_RANKS, *base.SPLITS]], on="bacdive_id")
data = data[data.accession.isin(set(np.load("data/pfam_matrix.npz")["accession"]))]
rows = []
for drug, dd in data.groupby("analyte_norm"):
    dd = dd.reset_index(drop=True)
    T = pd.get_dummies(dd[base.TAX_RANKS].astype(str)).to_numpy(np.float32)
    y = dd.label.to_numpy().astype(int)
    for split in base.SPLITS:
        for k in sorted(dd[split].unique()):
            te = (dd[split] == k).to_numpy(); tr = ~te
            for name, model in base.make_models().items():
                model.fit(T[tr], y[tr])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v = matthews_corrcoef(y[te], model.predict(T[te]))
                rows.append({"drug": drug, "split": split.removeprefix("fold_"),
                             "model": "tax " + name, "fold": int(k), "mcc": v})
t = pd.DataFrame(rows)
t.to_csv("results/baseline_taxonomy_trained_folds.csv", index=False,
         float_format="%.3f", lineterminator="\n")
g = pd.read_csv("results/baseline_amrgenes_folds.csv")
p = pd.read_csv("results/baseline_pfam_amr_folds.csv")
allf = pd.concat([t,
                  g[g.model == "taxonomy"],
                  g[g.model.isin(["logreg+tax", "forest+tax"])].assign(model=lambda d: "genes " + d.model),
                  p[p.model.isin(["logreg", "forest", "logreg+tax", "forest+tax"])].assign(model=lambda d: "pfam " + d.model)])
f = allf.pivot_table(index=["split", "drug", "fold"], columns="model", values="mcc")
order = ["taxonomy", "tax logreg", "tax forest", "genes logreg+tax", "genes forest+tax",
         "pfam logreg", "pfam forest", "pfam logreg+tax", "pfam forest+tax"]
for split in ["genus", "family"]:
    gg = f.loc[split][order]
    print(f"\n{split} split: mean MCC over folds")
    print(gg.groupby(level="drug").mean().round(2).rename(index=lambda i: i[:15]).to_string())
    best_tax = gg[["taxonomy", "tax logreg", "tax forest"]].max(axis=1)
    won = (gg.drop(columns=["taxonomy", "tax logreg", "tax forest"]).sub(best_tax, axis=0) > 0)
    print(f"{split}: folds (of 5) beating the BEST of the three taxonomy models in that fold")
    print(won.groupby(level="drug").sum().rename(index=lambda i: i[:15]).to_string())
