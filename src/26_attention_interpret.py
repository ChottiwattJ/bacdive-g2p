"""What does the attention network (25) look at? Name the proteins.

    python src/26_attention_interpret.py        (g2p env; after 25 --final)

25 --final trains the attention network on all strains (5 seeds) and saves,
for each genome and each of the 8 drugs, the 20 proteins with the highest
attention (averaged over seeds). In-sample on purpose, as in 18: this asks
what the model uses, not how well it does (that is 25's out-of-fold run).

Per drug:
1. How often is the most-attended protein / one of the top 5 / top 20 a
   known resistance gene (AMRFinderPlus HMM hit, type AMR, data/amr_hits),
   and how often would that happen by chance? Chance for one genome with
   n proteins of which a are AMR genes: 1 - (1 - a/n)^k for the top k;
   averaged over genomes. Ratio > 1 = the model seeks those genes out.
2. The same for genes of the drug's own class (11's DRUG_CLASSES; e.g.
   ampicillin -> BETA-LACTAM).
3. In genomes that carry a gene of the drug's own class: is one of them in
   the top 5? Separately for resistant and susceptible strains.
4. The Pfam families of the top-5 proteins in resistant genomes, most
   common first, with names and whether they sit on an AMR gene.

Writes results/interpret_attention.csv (1-3 per drug),
results/interpret_attention_families.csv (4) and data/attn_top_annot.parquet.
"""

from __future__ import annotations

import csv
import gzip
import importlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
genes = importlib.import_module("11_baseline_amrgenes")
CLASSES = genes.DRUG_CLASSES
KS = [1, 5, 20]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-file", default="data/attn_top.parquet")
    ap.add_argument("--tag", default="", help="suffix for outputs (tests)")
    args = ap.parse_args()
    top = pd.read_parquet(args.top_file)
    top["genome"] = top.protein_id.str.split("|").str[0]
    want = set(top.protein_id)
    amr_sym, amr_cls = {}, {}
    n_amr = defaultdict(int)                    # genome -> AMR proteins
    n_cls = defaultdict(int)                    # (genome, class) -> proteins
    pfam = defaultdict(list)
    gens = sorted(top.genome.unique())
    for i, g in enumerate(gens, 1):
        p = Path("data/amr_hits") / f"{g}.tsv.gz"
        if p.exists():
            seen = {}
            with gzip.open(p, "rt", newline="") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    if r.get("type") == "AMR" and r["protein_id"] not in seen:
                        seen[r["protein_id"]] = (r["gene_symbol"], r["class"])
            for pid, (s, c) in seen.items():
                n_amr[g] += 1
                for cl in set(CLASSES.values()):
                    if cl in c:
                        n_cls[(g, cl)] += 1
                if pid in want:
                    amr_sym[pid], amr_cls[pid] = s, c
        with gzip.open(Path("data/pfam_hits") / f"{g}.tsv.gz", "rt", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["protein_id"] in want and int(r["n_domains"]) >= 1:
                    pfam[r["protein_id"]].append(r["pfam"])
        if i % 500 == 0:
            print(f"  read hits for {i:,}/{len(gens):,} genomes", flush=True)

    top["amr_symbol"] = top.protein_id.map(amr_sym).fillna("")
    top["amr_class"] = top.protein_id.map(amr_cls).fillna("")
    top["pfam"] = top.protein_id.map(lambda p: ";".join(pfam.get(p, [])))
    top.to_parquet(f"data/attn_top_annot{args.tag}.parquet", index=False)
    names = pd.read_csv("data/pfam_names.tsv", sep="\t", dtype=str).set_index("pfam")

    rows, fam_rows = [], []
    for drug, d in top.groupby("drug"):
        cl = CLASSES.get(drug, "")
        short = drug[:15]
        g = d.drop_duplicates("bacdive_id").set_index("bacdive_id")
        n = g.n_proteins.astype(float)
        a_any = g.genome.map(n_amr).fillna(0)
        a_cls = g.genome.map(lambda x: n_cls.get((x, cl), 0))
        d = d.assign(is_amr=d.amr_symbol != "", is_cls=d.amr_class.str.contains(cl))
        rec = {"drug": drug, "class": cl, "genomes": len(g),
               "with_amr_gene": float((a_any > 0).mean()),
               "with_class_gene": float((a_cls > 0).mean())}
        for k in KS:
            dk = d[d["rank"] <= k].groupby("bacdive_id")
            rec[f"amr_top{k}"] = float(dk.is_amr.any().mean())
            rec[f"amr_top{k}_chance"] = float((1 - (1 - a_any / n) ** k).mean())
            rec[f"cls_top{k}"] = float(dk.is_cls.any().mean())
            rec[f"cls_top{k}_chance"] = float((1 - (1 - a_cls / n) ** k).mean())
        has = a_cls[a_cls > 0].index
        t5 = d[(d["rank"] <= 5) & d.bacdive_id.isin(has)].groupby("bacdive_id").is_cls.any()
        lab = g.loc[has, "label"]
        rec["carriers_R"] = int((lab == 1).sum())
        rec["carriers_S"] = int((lab == 0).sum())
        rec["carriers_R_cls_in_top5"] = float(t5[lab[lab == 1].index].mean()) if (lab == 1).any() else np.nan
        rec["carriers_S_cls_in_top5"] = float(t5[lab[lab == 0].index].mean()) if (lab == 0).any() else np.nan
        rows.append(rec)

        r5 = d[(d["rank"] <= 5) & (d.label == 1)]
        nR = r5.bacdive_id.nunique()
        fam = (r5.assign(f=r5.pfam.str.split(";")).explode("f").query("f != ''")
               .drop_duplicates(["bacdive_id", "f"]))
        cnt = fam.groupby("f").bacdive_id.nunique().sort_values(ascending=False).head(10)
        on_amr = fam[fam.is_amr].groupby("f").amr_symbol.agg(
            lambda s: ", ".join(s.value_counts().index[:3]))
        print(f"\n{short}: {len(g):,} genomes | carry any AMR gene {rec['with_amr_gene']:.0%}, "
              f"a {cl or '-'} gene {rec['with_class_gene']:.0%}")
        for k in KS:
            print(f"  top {k:>2}: AMR gene in {rec[f'amr_top{k}']:5.1%} of genomes "
                  f"(chance {rec[f'amr_top{k}_chance']:5.1%}) | {cl or '-'} gene "
                  f"{rec[f'cls_top{k}']:5.1%} (chance {rec[f'cls_top{k}_chance']:5.1%})")
        if len(has):
            print(f"  genomes carrying a {cl} gene: it is in the top 5 for "
                  f"{rec['carriers_R_cls_in_top5']:.0%} of {rec['carriers_R']} resistant, "
                  f"{rec['carriers_S_cls_in_top5']:.0%} of {rec['carriers_S']} susceptible")
        print(f"  Pfam families of the top-5 proteins in the {nR} resistant genomes:")
        for f, c in cnt.items():
            nm = names.loc[f, "name"] if f in names.index else "?"
            print(f"    {c / nR:4.0%}  {f}  {str(nm)[:30]:30s}  {on_amr.get(f, '')[:30]}")
            fam_rows.append({"drug": drug, "pfam": f, "name": nm,
                             "share_of_resistant_genomes": c / nR,
                             "amr_symbols": on_amr.get(f, "")})
    pd.DataFrame(rows).to_csv(f"results/interpret_attention{args.tag}.csv", index=False,
                              float_format="%.3f", lineterminator="\n")
    pd.DataFrame(fam_rows).to_csv(f"results/interpret_attention_families{args.tag}.csv", index=False,
                                  float_format="%.3f", lineterminator="\n")
    print(f"\nwrote results/interpret_attention{args.tag}.csv, "
          f"interpret_attention_families{args.tag}.csv, data/attn_top_annot{args.tag}.parquet")


if __name__ == "__main__":
    main()
