"""ESM-2 cluster models vs Pfam models vs taxonomy, fold by fold.

    python src/15_compare_esm.py

Needs results/baseline_pfam_amr_folds.csv (09), results/baseline_esm_k*_amr_folds.csv
(09 --features esm_k*), results/baseline_taxonomy_trained_folds.csv (12).

All models were run on the same strains and the same folds, so they are
compared fold by fold (paired):
- against the BEST of the three taxonomy references in each fold
  (majority vote, trained logreg, trained forest), as in 12; strict on
  purpose
- ESM against Pfam, the same model type on each side (logreg vs logreg, ...)

Writes results/compare_esm_amr.csv: per split, drug, ESM feature set and
model: mean MCC of ESM, Pfam and best taxonomy, mean differences, and
folds (of 5) won.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MODELS = ["logreg", "forest", "logreg+tax", "forest+tax"]
TAX = ["taxonomy", "tax logreg", "tax forest"]


def main():
    pf = pd.read_csv("results/baseline_pfam_amr_folds.csv")
    tax = pd.concat([pf[pf.model == "taxonomy"],
                     pd.read_csv("results/baseline_taxonomy_trained_folds.csv")])
    key = ["split", "drug", "fold"]
    best_tax = tax.pivot_table(index=key, columns="model", values="mcc")[TAX].max(axis=1)
    pfam = pf[pf.model.isin(MODELS)].pivot_table(index=key, columns="model", values="mcc")

    rows = []
    for path in sorted(Path("results").glob("baseline_esm_k*_amr_folds.csv"),
                       key=lambda p: int(p.name.split("_k")[1].split("_")[0])):
        feat = path.name.removeprefix("baseline_").removesuffix("_amr_folds.csv")
        esm = (pd.read_csv(path).query("model in @MODELS")
               .pivot_table(index=key, columns="model", values="mcc"))
        assert esm.index.equals(pfam.index), f"{feat}: folds differ from Pfam"
        for m in MODELS:
            t = pd.DataFrame({"esm": esm[m], "pfam": pfam[m], "tax": best_tax})
            for (split, drug), g in t.groupby(level=["split", "drug"]):
                rows.append({
                    "split": split, "drug": drug, "features": feat, "model": m,
                    "esm": g.esm.mean(), "pfam": g.pfam.mean(), "best_tax": g.tax.mean(),
                    "esm_minus_tax": (g.esm - g.tax).mean(),
                    "esm_won_vs_tax": int((g.esm > g.tax).sum()),
                    "pfam_won_vs_tax": int((g.pfam > g.tax).sum()),
                    "esm_minus_pfam": (g.esm - g.pfam).mean(),
                    "esm_won_vs_pfam": int((g.esm > g.pfam).sum()),
                    "n_folds": len(g)})
    res = pd.DataFrame(rows)
    res.to_csv("results/compare_esm_amr.csv", index=False, float_format="%.3f",
               lineterminator="\n")

    short = res.assign(drug=res.drug.str.slice(0, 15))
    for split in ["random", "genus", "family"]:
        s = short[short.split == split]
        for m in MODELS:
            t = s[s.model == m].pivot_table(
                index="drug", columns="features",
                values=["esm", "esm_won_vs_tax", "esm_won_vs_pfam"])
            base = s[(s.model == m)].groupby("drug")[["pfam", "best_tax",
                                                      "pfam_won_vs_tax"]].first()
            base.columns = pd.MultiIndex.from_tuples(
                [("pfam", "MCC"), ("best tax", "MCC"), ("pfam", "won/tax")])
            out = pd.concat([base.round(2)] + [
                pd.DataFrame({
                    (f, "MCC"): t[("esm", f)].round(2),
                    (f, "won/tax"): t[("esm_won_vs_tax", f)].astype(int),
                    (f, "won/pfam"): t[("esm_won_vs_pfam", f)].astype(int)})
                for f in t["esm"].columns], axis=1)
            print(f"\n{split} split, {m}: mean MCC over 5 folds; folds won "
                  f"vs best taxonomy and vs Pfam ({m})\n{out.to_string()}")
    print("\nwrote results/compare_esm_amr.csv")


if __name__ == "__main__":
    main()
