"""Do the rRNA alleles from 33 predict resistance? And do they help?

    python src/34_rrna_eval.py          (g2p env; ~2 min)

The RNA counterpart of src/30, and the same two questions in the same order.

0. COVERAGE first, because it caps everything else. How many genomes yield a
   full-length 16S and 23S at all, and how many copies? rRNA operons are
   repeats, so assemblies collapse or break them. A genome with no gene
   cannot contribute, and a position is only worth testing on the genomes
   that have it.

   The four universally conserved anchors (G530, A1492, A1493, A2451) are
   checked here as well. A genome that disagrees with them has a bad
   extraction, not an interesting allele, and is reported.

1. ASSOCIATION. For each position and the drug it acts on, how often does a
   strain carry a base other than E. coli's, among resistant strains and
   among susceptible ones? A mechanism should show a clear excess in the
   resistant group. Because nearly everything in this dataset tracks lineage
   (steps 9, 11, 12, 15), the same comparison is repeated with labels
   shuffled among the strains of each genus: if the excess survives that, it
   is finer than genus and therefore interesting.

   Read "mixed genera" BEFORE the p-value. If an allele never varies inside a
   genus, every member shares it, so permuting labels within the genus leaves
   the 2x2 table untouched - null == observed and p == 1.00 by arithmetic,
   not by evidence. A p of 1.00 beside 0 mixed genera is not a weak test; it
   is the strongest available statement that the allele IS a genus-level
   constant, and so can carry nothing a genus label does not already carry.

   A genome's allele is taken as the majority base over its copies, with
   disagreement between copies reported separately - that heterogeneity is
   itself the interesting case for rRNA, though assembly collapse means we
   mostly cannot see it.

2. USEFULNESS. Writes data/pfamrrna_matrix.npz - the Pfam matrix with the
   rRNA alleles appended as one-hot columns - so the network runs unchanged:

     python src/16_multitask_nn.py --features pfamrrna \
         --splits-file results/splits_gtdb.csv \
         --splits fold_d005 fold_d015 fold_d025 fold_d040 \
         --tag _gtdb --all-drugs 30

Writes results/rrna_association.csv, results/rrna_coverage.csv and
data/pfamrrna_matrix.npz.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

PERM = 200
MIN_SEEN = 20          # an allele needs this many genomes to get its own column
ANCHORS = {530, 1492, 1493, 2451}
WT = {523: "T", 526: "C", 527: "G", 530: "G", 912: "C", 915: "A",
      1408: "A", 1409: "C", 1491: "G", 1492: "A", 1493: "A",
      2058: "A", 2059: "A", 2061: "G", 2062: "A", 2451: "A",
      2452: "C", 2503: "A", 2611: "C"}
DRUGS = {
 526: ["streptomycin"], 527: ["streptomycin"], 912: ["streptomycin"],
 915: ["streptomycin"],
 1408: ["kanamycin", "gentamicin"], 1409: ["kanamycin", "gentamicin"],
 1491: ["kanamycin", "gentamicin"],
 2058: ["erythromycin"], 2059: ["erythromycin"], 2611: ["erythromycin"],
 2061: ["chloramphenicol"], 2062: ["chloramphenicol"],
 2452: ["chloramphenicol"], 2503: ["chloramphenicol"],
}


def load_hits(path="data/rrna_hits.jsonl"):
    """-> wide frame (one row per genome, one column per position) + coverage."""
    allele, cover, hetero = {}, [], []
    with open(path) as fh:
        for line in fh:
            try:                      # 33 appends as it goes; tolerate a
                rec = json.loads(line)    # half-written last line
            except json.JSONDecodeError:
                print("  (ignoring an incomplete last line - 33 still running)")
                break
            g = rec["genome"]
            per_gene = {}
            for gene, copy, bases, L, frac in rec["rows"]:
                per_gene.setdefault(gene, []).append((bases, L, frac))
            cover.append({
                "genome": g,
                "copies_16S": len(per_gene.get("16S", [])),
                "copies_23S": len(per_gene.get("23S", [])),
                "len_16S": per_gene.get("16S", [({}, 0, 0)])[0][1],
                "len_23S": per_gene.get("23S", [({}, 0, 0)])[0][1],
            })
            row = {}
            for gene, copies in per_gene.items():
                for pos in {int(p) for b, _, _ in copies for p in b}:
                    seen = [b[str(pos)] for b, _, _ in copies if str(pos) in b]
                    seen = [x for x in seen if x in "ACGT"]
                    if not seen:
                        continue
                    c = Counter(seen)
                    row[pos] = c.most_common(1)[0][0]
                    if len(c) > 1:
                        hetero.append({"genome": g, "pos": pos,
                                       "alleles": dict(c)})
            allele[g] = row
    wide = pd.DataFrame.from_dict(allele, orient="index")
    wide.index.name = "genome"
    return wide, pd.DataFrame(cover), pd.DataFrame(hetero)


def main():
    wide, cover, hetero = load_hits()
    n = len(cover)
    print(f"{n:,} genomes scanned\n")

    # ---- 0. coverage ----
    full16 = (cover.copies_16S > 0).sum()
    full23 = (cover.copies_23S > 0).sum()
    both = ((cover.copies_16S > 0) & (cover.copies_23S > 0)).sum()
    print(f"full-length 16S in {full16:,} ({full16/n:.1%}) | "
          f"23S in {full23:,} ({full23/n:.1%}) | both in {both:,} ({both/n:.1%})")
    cc = cover[cover.copies_16S > 0].copies_16S
    print(f"16S copies per genome: median {int(cc.median())}, "
          f"range {cc.min()}-{cc.max()}, mean {cc.mean():.2f}")
    cover.to_csv("results/rrna_coverage.csv", index=False, lineterminator="\n")

    print("\nanchor conservation (a genome disagreeing here has a bad extraction):")
    bad = set()
    for p in sorted(ANCHORS):
        if p not in wide.columns:
            continue
        col = wide[p].dropna()
        ok = (col == WT[p]).sum()
        print(f"  {p:5d} = {WT[p]}: {ok:,}/{len(col):,} ({ok/max(len(col),1):.2%})")
        bad |= set(col.index[col != WT[p]])
    print(f"  genomes failing at least one anchor: {len(bad):,} "
          f"-> excluded from the association test")
    wide = wide.drop(index=[g for g in bad if g in wide.index])

    if len(hetero):
        print(f"\ncopies disagree within a genome at {len(hetero):,} "
              f"(genome, position) pairs, {hetero.genome.nunique():,} genomes "
              f"- assembly collapse means this is a floor, not the truth")

    print("\nallele spectrum (E. coli wild-type first):")
    for p in sorted(wide.columns):
        c = wide[p].value_counts()
        nonwt = int(c.drop(labels=[WT[p]], errors="ignore").sum())
        tag = " anchor" if p in ANCHORS else ""
        others = {b: int(v) for b, v
                  in c.drop(labels=[WT[p]], errors="ignore").head(4).items()}
        print(f"  {p:5d}{tag:7s} wt {WT[p]} in {int(c.get(WT[p], 0)):,} | "
              f"other {nonwt:,} ({nonwt/max(c.sum(),1):.2%}) {others}")

    # ---- 1. association, with the within-genus shuffle ----
    m = np.load("data/pfam_matrix.npz", allow_pickle=True)
    acc_of = dict(zip(m["genome"], m["accession"]))
    w = wide.reset_index()
    w["accession"] = w.genome.map(acc_of)
    w = w[w.accession.notna()]

    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    splits = pd.read_csv("results/splits_gtdb.csv")
    data = (labels.drop(columns=["genus", "family"])
            .merge(splits[["bacdive_id", "genus"]], on="bacdive_id")
            .merge(w.drop(columns="genome"), on="accession", how="inner"))
    print(f"\n{data.bacdive_id.nunique():,} strains with rRNA and a label | "
          f"{len(data):,} labels")

    rng = np.random.default_rng(0)
    rows = []
    print(f"\n{'pos':>5} {'drug':16s} {'n_R':>5} {'n_S':>5} "
          f"{'non-wt in R':>12} {'in S':>8} {'shuffled R':>11} {'p':>6} "
          f"{'mixed genera':>13}")
    for pos in sorted(p for p in DRUGS if p in data.columns):
        for drug in DRUGS[pos]:
            d = data[(data.analyte_norm == drug) & data[pos].notna()]
            if len(d) < 30:
                continue
            y = d.label.to_numpy().astype(bool)
            nonwt = (d[pos].to_numpy() != WT[pos])
            if nonwt.sum() == 0:
                print(f"{pos:5d} {drug[:16]:16s} {y.sum():5d} {(~y).sum():5d} "
                      f"{'absent':>12} {'absent':>8} {'-':>11} {'-':>6} "
                      f"{0:13d}")
                rows.append({"pos": pos, "drug": drug, "n_R": int(y.sum()),
                             "n_S": int((~y).sum()), "frac_R": 0.0,
                             "frac_S": 0.0, "shuffled_R": np.nan, "p": np.nan,
                             "mixed_genera": 0,
                             "genera": int(d.genus.nunique())})
                continue
            fR, fS = nonwt[y].mean(), nonwt[~y].mean()
            obs = fR - fS
            gi = pd.factorize(d.genus)[0]
            null = np.empty(PERM)
            for i in range(PERM):
                ys = y.copy()
                for g in np.unique(gi):
                    sel = gi == g
                    ys[sel] = rng.permutation(y[sel])
                null[i] = nonwt[ys].mean() - nonwt[~ys].mean()
            p = float((np.abs(null) >= abs(obs)).mean())
            # the number the p-value depends on: genera where the allele varies
            gg = d.assign(_nw=nonwt).groupby("genus")._nw
            mixed = int(((gg.size() >= 2) & (gg.nunique() > 1)).sum())
            print(f"{pos:5d} {drug[:16]:16s} {y.sum():5d} {(~y).sum():5d} "
                  f"{fR:11.1%} {fS:7.1%} {null.mean() + fS:10.1%} {p:6.2f} "
                  f"{mixed:13d}")
            rows.append({"pos": pos, "drug": drug, "n_R": int(y.sum()),
                         "n_S": int((~y).sum()), "frac_R": float(fR),
                         "frac_S": float(fS),
                         "shuffled_R": float(null.mean() + fS), "p": p,
                         "mixed_genera": mixed,
                         "genera": int(d.genus.nunique())})
    out = pd.DataFrame(rows)
    out.to_csv("results/rrna_association.csv", index=False, lineterminator="\n")
    print("\nwrote results/rrna_association.csv")

    # ---- 2. features ----
    X, acc = m["X"], m["accession"]
    extra, names = [], []
    pos_of = {a: i for i, a in enumerate(acc)}
    for pos in sorted(p for p in DRUGS if p in wide.columns):
        col = w.set_index("accession")[pos]
        for base in ["A", "C", "G", "T"]:
            if base == WT[pos]:
                continue
            v = np.zeros(len(acc), np.uint8)
            hit = col[col == base]
            idx = [pos_of[a] for a in hit.index if a in pos_of]
            if len(idx) < MIN_SEEN:
                continue
            v[idx] = 1
            extra.append(v)
            names.append(f"rRNA_{pos}{base}")
    if extra:
        Xn = np.hstack([X, np.stack(extra, axis=1)])
        cols = np.concatenate([m["pfam"], np.array(names)])
    else:
        Xn, cols = X, m["pfam"]
    np.savez_compressed("data/pfamrrna_matrix.npz", X=Xn,
                        bacdive_id=m["bacdive_id"], accession=acc,
                        genome=m["genome"], pfam=cols)
    print(f"wrote data/pfamrrna_matrix.npz: {Xn.shape[0]:,} x {Xn.shape[1]:,} "
          f"({len(names)} rRNA columns: {', '.join(names) if names else 'none'})")
    if not names:
        print("  no allele reaches MIN_SEEN =", MIN_SEEN,
              "- there is nothing for a model to use")


if __name__ == "__main__":
    main()
