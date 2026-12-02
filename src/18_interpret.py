"""What does the Pfam model actually use? Name the families and the genes.

    python src/18_interpret.py                 # all 8 drugs
    python src/18_interpret.py --drugs chloramphenicol ampicillin --top 15

The stage-9 interpretation step planned on 2026-11-22: when a model says a
protein drove the prediction, show a readable name instead of an id. Pfam
already names families ("Chloramphenicol acetyltransferase"); AMRFinderPlus
(10) names genes (catA1, blaTEM). Prokka/Bakta are not needed for this: the
gene symbols are already in data/amr_hits/.

Asks, per drug:
1. Which Pfam families push the model towards "resistant"?
   L2 logistic regression (09 settings: C=0.1, balanced, liblinear) fitted
   on ALL strains of that drug. In-sample on purpose: this asks what the
   model uses, not how well it does. Accuracy comes from 09's folds.
2. Is each family carried more often by resistant than by sensitive strains?
3. Do the proteins carrying it also match a known resistance gene?
   Joins data/pfam_hits/<acc>.tsv.gz with data/amr_hits/<acc>.tsv.gz on
   protein_id, over the genomes that have at least one AMR hit.
4. Is the drug's own resistance class (11's DRUG_CLASSES) among them?

Inputs: data/pfam_matrix.npz (07), data/pfam/Pfam-A.hmm (family names),
data/pfam_hits/ + data/amr_hits/ (06, 10), results/splits_amr.csv (08),
data/dataset_antibiotic.parquet (04).

Writes
- data/pfam_names.tsv            pfam -> name, description (built once)
- results/interpret_pfam_amr.csv one row per (drug, family) in the top list
and prints a readable report.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
base = importlib.import_module("09_baseline_pfam")
genes = importlib.import_module("11_baseline_amrgenes")

NAMES = Path("data/pfam_names.tsv")


def pfam_names(hmm: Path) -> pd.DataFrame:
    """pfam accession -> short name and description, from the HMM headers."""
    if NAMES.exists():
        return pd.read_csv(NAMES, sep="\t", dtype=str).set_index("pfam")
    rows, cur = [], {}
    with hmm.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("NAME "):
                cur = {"name": line[5:].strip()}
            elif line.startswith("ACC   "):
                cur["pfam"] = line[6:].strip().split(".")[0]
            elif line.startswith("DESC  "):
                cur["desc"] = line[6:].strip()
            elif line.startswith("//") and cur.get("pfam"):
                rows.append({"pfam": cur["pfam"], "name": cur.get("name", ""),
                             "desc": cur.get("desc", "")})
                cur = {}
    df = pd.DataFrame(rows).drop_duplicates("pfam")
    df.to_csv(NAMES, sep="\t", index=False, lineterminator="\n")
    print(f"wrote {NAMES} ({len(df):,} families)", flush=True)
    return df.set_index("pfam")


ON_AMR = Path("data/pfam_on_amr.tsv")


def amr_protein_families() -> tuple[dict[str, Counter], dict[str, Counter]]:
    """Pfam family -> Counters of the AMR gene symbols, and of the drug
    classes, found on the same proteins.

    Only genomes with at least one AMR hit are read, so this is a few
    hundred files rather than 2,488. Cached in data/pfam_on_amr.tsv.
    """
    if ON_AMR.exists():
        d = pd.read_csv(ON_AMR, sep="\t", dtype=str).fillna("")
        sym = {r.pfam: Counter(dict(p.split(":") for p in r.symbols.split(";") if p))
               for r in d.itertuples()}
        cls = {r.pfam: Counter(dict(p.split(":") for p in r.classes.split(";") if p))
               for r in d.itertuples()}
        return sym, cls
    amr: dict[str, dict[str, tuple[str, str]]] = {}
    for p in sorted(Path("data/amr_hits").glob("*.tsv.gz")):
        with gzip.open(p, "rt", newline="") as fh:
            hits = {r["protein_id"]: (r["gene_symbol"], r["class"])
                    for r in csv.DictReader(fh, delimiter="\t")
                    if r.get("type") == "AMR"}
        if hits:
            amr[p.name[:-7]] = hits
    sym: dict[str, Counter] = defaultdict(Counter)
    cls: dict[str, Counter] = defaultdict(Counter)
    for i, (acc, hits) in enumerate(amr.items(), 1):
        hp = Path("data/pfam_hits") / f"{acc}.tsv.gz"
        if not hp.exists():
            continue
        with gzip.open(hp, "rt", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if int(r["n_domains"]) >= 1 and r["protein_id"] in hits:
                    s, c = hits[r["protein_id"]]
                    sym[r["pfam"]][s] += 1
                    cls[r["pfam"]][c] += 1
        if i % 400 == 0:
            print(f"  scanned {i:,}/{len(amr):,} genomes with AMR hits", flush=True)
    pd.DataFrame([{"pfam": f,
                   "symbols": ";".join(f"{k}:{v}" for k, v in sym[f].items()),
                   "classes": ";".join(f"{k}:{v}" for k, v in cls[f].items())}
                  for f in sym]).to_csv(ON_AMR, sep="\t", index=False,
                                        lineterminator="\n")
    print(f"{len(amr):,} genomes have an AMR gene | {len(sym):,} Pfam families "
          f"sit on an AMR protein | cached in {ON_AMR}", flush=True)
    return sym, cls


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drugs", nargs="*", default=None)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--pfam", type=Path, default=Path("data/pfam/Pfam-A.hmm"))
    args = ap.parse_args()

    names = pfam_names(args.pfam)
    on_amr, on_class = amr_protein_families()

    m = np.load("data/pfam_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    keep = (freq >= base.MIN_FAMILY_FRAC) & (freq < 1)
    X_all = present[:, keep].astype(np.float32)
    fams = m["pfam"][keep]
    row_of = {a: i for i, a in enumerate(m["accession"])}

    splits = pd.read_csv("results/splits_amr.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels.drop(columns=["genus", "family"]).merge(
        splits[["bacdive_id", *base.TAX_RANKS]], on="bacdive_id")
    data = data[data.accession.isin(row_of)]
    drugs = args.drugs or sorted(data.analyte_norm.unique())

    rows = []
    for drug in drugs:
        dd = data[data.analyte_norm.str.startswith(drug)].reset_index(drop=True)
        if dd.empty:
            sys.exit(f"no labels for {drug}")
        full = dd.analyte_norm.iloc[0]
        X = X_all[dd.accession.map(row_of).to_numpy()]
        y = dd.label.to_numpy().astype(int)
        model = base.make_models()["logreg"]
        model.fit(X, y)
        w = model.coef_[0]
        want = genes.DRUG_CLASSES.get(full, "")
        print(f"\n{'=' * 100}\n{full[:60]}  n={len(y):,}  resistant {y.mean():.0%}"
              f"  |  expected gene class: {want}\n{'=' * 100}")
        print(f"{'Pfam':9s} {'weight':>7s} {'in R':>6s} {'in S':>6s}  "
              f"{'family':28s} on AMR proteins named")
        for j in np.argsort(-w)[:args.top]:
            f = fams[j]
            inr, ins = X[y == 1, j].mean(), X[y == 0, j].mean()
            sym = on_amr.get(f, Counter())
            top_sym = ", ".join(f"{s}" for s, _ in sym.most_common(3))
            nm = names.loc[f, "name"] if f in names.index else "?"
            desc = names.loc[f, "desc"] if f in names.index else ""
            print(f"{f:9s} {w[j]:7.3f} {inr:6.0%} {ins:6.0%}  {str(nm)[:28]:28s} "
                  f"{top_sym[:40]}")
            rows.append({"drug": full, "pfam": f, "weight": round(float(w[j]), 3),
                         "frac_resistant": round(float(inr), 3),
                         "frac_sensitive": round(float(ins), 3),
                         "name": nm, "desc": desc,
                         "amr_gene_symbols": ";".join(s for s, _ in sym.most_common(5))})
        n_amr = sum(1 for j in np.argsort(-w)[:args.top] if fams[j] in on_amr)
        print(f"  -> {n_amr}/{args.top} of the top families sit on a known "
              f"resistance protein somewhere in the data")

        # where do the drug's OWN mechanism families rank, of 15,252?
        if want:
            rank = {f: r for r, f in enumerate(fams[np.argsort(-w)], 1)}
            mech = [f for f in fams
                    if any(want in c for c in on_class.get(f, Counter()))]
            mech.sort(key=lambda f: rank[f])
            print(f"  families carrying a {want} gene somewhere in the data, "
                  f"by rank of {len(fams):,}:")
            for f in mech[:5]:
                j = int(np.flatnonzero(fams == f)[0])
                inr, ins = X[y == 1, j].mean(), X[y == 0, j].mean()
                nm = names.loc[f, "name"] if f in names.index else "?"
                print(f"     #{rank[f]:>6,}  {f:9s} w={w[j]:+.3f}  in R {inr:4.0%} "
                      f"vs S {ins:4.0%}  {str(nm)[:26]:26s} "
                      f"{', '.join(s for s, _ in on_amr[f].most_common(3))[:34]}")
            if not mech:
                print("     none: no genome in the data carries one")

    out = pd.DataFrame(rows)
    out.to_csv("results/interpret_pfam_amr.csv", index=False, lineterminator="\n")
    print(f"\nwrote results/interpret_pfam_amr.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
