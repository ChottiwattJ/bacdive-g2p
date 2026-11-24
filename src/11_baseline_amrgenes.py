"""Per-drug models on known resistance genes, compared with Pfam and taxonomy.

    python src/11_baseline_amrgenes.py

Inputs: data/amr_hits/*.tsv.gz (10), results/splits_amr.csv (08),
data/dataset_antibiotic.parquet (04), results/baseline_pfam_amr_folds.csv
(09, for the paired comparison with Pfam on the same folds).

Writes
- data/amr_genes.parquet             one row per resistance-gene hit
                                      (genome, accession, protein, family, class)
- results/baseline_amrgenes.csv      out-of-fold MCC / balanced accuracy
- results/baseline_amrgenes_folds.csv MCC per fold

Models (same folds and labels as 09; settings fixed in advance):
- rule:        resistant if the genome carries any AMR gene of the drug's
               class (DRUG_CLASSES below). No training at all. For O/129
               the trimethoprim (dfr) mapping is a hypothesis: both inhibit
               dihydrofolate reductase.
- logreg/forest (genes): presence of each AMR-type gene family (AMRFinderPlus
               node_id) found in >= 2 genomes; same settings as 09.
- logreg+tax/forest+tax (genes): the same plus one-hot taxonomy.
- taxonomy:    the genome-free reference from 09.
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).parent))
base = importlib.import_module("09_baseline_pfam")

MIN_GENOMES = 2
# drug -> substring that the AMRFinderPlus class must contain
DRUG_CLASSES = {
    "chloramphenicol": "PHENICOL",
    "ampicillin": "BETA-LACTAM",
    "tetracycline": "TETRACYCLINE",
    "erythromycin": "MACROLIDE",
    "kanamycin": "AMINOGLYCOSIDE",
    "gentamicin": "AMINOGLYCOSIDE",
    "streptomycin": "AMINOGLYCOSIDE",
    "0129 (2,4-diamino-6,7-di-iso-propylpteridine phosphate)": "TRIMETHOPRIM",
}
MODELS = ["taxonomy", "rule", "logreg", "forest", "logreg+tax", "forest+tax"]


def load_hits(hits_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(hits_dir.glob("*.tsv.gz")):
        d = pd.read_csv(p, sep="\t", dtype=str)
        d.insert(0, "genome", p.name[:-7])
        frames.append(d)
    h = pd.concat(frames, ignore_index=True)
    h["accession"] = h["genome"].str.split(".").str[0]
    return h


def main():
    hits = load_hits(Path("data/amr_hits"))
    hits.to_parquet("data/amr_genes.parquet", index=False)
    amr = hits[hits["type"] == "AMR"]
    n_genomes = len(list(Path("data/amr_hits").glob("*.tsv.gz")))
    print(f"{n_genomes:,} genomes searched | {len(hits):,} hits "
          f"({len(amr):,} AMR) | {amr.accession.nunique():,} genomes with "
          f"an AMR gene")

    # genome x gene-family presence (AMR type only)
    pres = (amr.assign(v=1).pivot_table(index="accession", columns="node_id",
                                        values="v", aggfunc="max", fill_value=0))
    pres = pres.loc[:, pres.sum() >= MIN_GENOMES]
    print(f"features: {pres.shape[1]} AMR gene families in >= {MIN_GENOMES} genomes")
    class_sets = amr.groupby("accession")["class"].apply(set)

    splits = pd.read_csv("results/splits_amr.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels.drop(columns=["genus", "family"]).merge(
        splits[["bacdive_id", *base.TAX_RANKS, *base.SPLITS]], on="bacdive_id")
    searched = {p.name[:-7].split(".")[0] for p in Path("data/amr_hits").glob("*.tsv.gz")}
    data = data[data.accession.isin(searched)]

    results, fold_rows = [], []
    for drug, dd in data.groupby("analyte_norm"):
        dd = dd.reset_index(drop=True)
        G = pres.reindex(dd.accession).fillna(0).to_numpy(np.float32)
        T = pd.get_dummies(dd[base.TAX_RANKS].astype(str)).to_numpy(np.float32)
        feats = {"": G, "+tax": np.hstack([G, T])}
        y = dd.label.to_numpy().astype(int)
        cls = DRUG_CLASSES[drug]
        rule = np.array([any(cls in c for c in class_sets.get(a, set()))
                         for a in dd.accession]).astype(int)
        for split in base.SPLITS:
            preds = {m: np.zeros(len(dd), dtype=int) for m in MODELS}
            preds["rule"] = rule
            for k in sorted(dd[split].unique()):
                te = (dd[split] == k).to_numpy()
                tr = ~te
                preds["taxonomy"][te] = base.taxonomy_predict(dd[tr], dd[te])
                for suffix, F in feats.items():
                    for name, model in base.make_models().items():
                        model.fit(F[tr], y[tr])
                        preds[name + suffix][te] = model.predict(F[te])
                for m in MODELS:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        v = matthews_corrcoef(y[te], preds[m][te])
                    fold_rows.append({"drug": drug, "split": split.removeprefix("fold_"),
                                      "model": m, "fold": int(k), "mcc": v})
            for m in MODELS:
                results.append({
                    "drug": drug, "split": split.removeprefix("fold_"), "model": m,
                    "n": len(y), "n_resistant": int(y.sum()),
                    "rule_positive": int(rule.sum()),
                    "mcc": matthews_corrcoef(y, preds[m]),
                    "balanced_acc": balanced_accuracy_score(y, preds[m])})
        print(f"  {drug[:30]:30s} n={len(y):>5}  genomes with a {cls} gene: "
              f"{rule.sum():>4} ({rule.mean():.0%})", flush=True)

    res = pd.DataFrame(results)
    res.to_csv("results/baseline_amrgenes.csv", index=False, float_format="%.3f",
               lineterminator="\n")
    folds = pd.DataFrame(fold_rows)
    folds.to_csv("results/baseline_amrgenes_folds.csv", index=False,
                 float_format="%.3f", lineterminator="\n")

    # rule: how well does "carries a gene" line up with "resistant"?
    r = res[(res.model == "rule") & (res.split == "random")]
    print("\nrule 'carries a gene of the drug's class' vs label:")
    for _, row in r.iterrows():
        print(f"  {row.drug[:15]:15s} MCC {row.mcc:5.2f}  balanced acc "
              f"{row.balanced_acc:.2f}  (gene in {row.rule_positive}/{row.n})")

    # paired comparison with taxonomy and with Pfam, same folds
    pf = pd.read_csv("results/baseline_pfam_amr_folds.csv")
    pf = pf[pf.model.isin(["logreg", "forest"])].assign(model=lambda d: "pfam " + d.model)
    allf = pd.concat([folds.assign(model=lambda d: d.model.where(
        d.model.isin(["taxonomy", "rule"]), "genes " + d.model)), pf])
    f = allf.pivot_table(index=["split", "drug", "fold"], columns="model", values="mcc")
    order = ["taxonomy", "rule", "genes logreg", "genes forest",
             "genes logreg+tax", "genes forest+tax", "pfam logreg", "pfam forest"]
    for split in ["random", "genus", "family"]:
        g = f.loc[split][order]
        mean = g.groupby(level="drug").mean().round(2)
        won = (g.sub(g["taxonomy"], axis=0) > 0).groupby(level="drug").sum()
        print(f"\n{split} split: mean MCC over folds")
        print(mean.rename(index=lambda i: i[:15]).to_string())
        if split != "random":
            print(f"{split} split: folds (of 5) beating taxonomy")
            print(won.drop(columns="taxonomy").rename(index=lambda i: i[:15]).to_string())
    print("\nwrote results/baseline_amrgenes.csv and ..._folds.csv")


if __name__ == "__main__":
    main()
