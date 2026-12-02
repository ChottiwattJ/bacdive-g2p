"""Do the point mutations from 29 predict resistance? And do they help?

    python src/30_mutation_eval.py          (g2p env; ~1 min)

Two questions, in order.

1. ASSOCIATION. For each tracked position and the drug it is supposed to
   act on, how often does a strain carry a residue other than E. coli's,
   among resistant strains and among susceptible ones? A mechanism should
   show a clear excess in the resistant group. Because almost everything
   in this dataset tracks lineage (steps 9, 11, 12), the same comparison
   is repeated with the labels shuffled among the strains of each genus:
   if the excess survives that, it is finer than genus.

2. USEFULNESS. Writes data/pfammut_matrix.npz - the Pfam presence/absence
   matrix with the mutation features appended as one-hot columns - so the
   existing network can be run on it unchanged:

     python src/16_multitask_nn.py --features pfammut \
         --splits-file results/splits_gtdb.csv \
         --splits fold_d005 fold_d015 fold_d025 fold_d040 \
         --tag _gtdb --all-drugs 30

   and compared with the Pfam-only run of the same shape.

Writes results/mutation_association.csv and data/pfammut_matrix.npz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERM = 200
MIN_SEEN = 20          # a residue must appear this often to get its own column


def main():
    mut = pd.read_parquet("data/mutation_features.parquet")
    notes = pd.read_csv("results/mutation_positions.csv")
    m = np.load("data/pfam_matrix.npz", allow_pickle=True)
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    splits = pd.read_csv("results/splits_gtdb.csv")

    acc_of_genome = dict(zip(m["genome"], m["accession"]))
    mut = mut.reset_index().rename(columns={"index": "genome"})
    mut["accession"] = mut.genome.map(acc_of_genome)

    data = (labels.drop(columns=["genus", "family"])
            .merge(splits[["bacdive_id", "genus"]], on="bacdive_id")
            .merge(mut, on="accession", how="inner"))
    print(f"{data.bacdive_id.nunique():,} strains | {len(data):,} labels")

    rng = np.random.default_rng(0)
    rows = []
    print("\nposition          drug             n_R  n_S   non-E.coli in R   in S"
          "    shuffled-in-genus R")
    for _, nt in notes.iterrows():
        feat, wt = nt.feature, nt.wild_type
        for drug in str(nt.drugs).split(";"):
            d = data[(data.analyte_norm == drug) & data[feat].notna()]
            d = d[d[feat].str.isalpha()]
            if len(d) < 30:
                continue
            y = d.label.to_numpy().astype(int)
            alt = (d[feat].to_numpy() != wt).astype(int)
            gen = d.genus.to_numpy()
            fR = float(alt[y == 1].mean()) if (y == 1).any() else np.nan
            fS = float(alt[y == 0].mean()) if (y == 0).any() else np.nan
            order = np.argsort(gen, kind="stable")
            st = np.flatnonzero(np.r_[True, gen[order][1:] != gen[order][:-1]])
            blocks = np.split(order, st[1:])
            perm = []
            for _ in range(PERM):
                ys = y.copy()
                for b in blocks:
                    ys[b] = y[rng.permutation(b)]
                perm.append(alt[ys == 1].mean() if (ys == 1).any() else np.nan)
            pexp = float(np.nanmean(perm))
            # one-sided: how often does the shuffle reach the real excess?
            pval = float((np.array(perm) >= fR).mean())
            rows.append({"feature": feat, "drug": drug, "n_resistant": int((y == 1).sum()),
                         "n_susceptible": int((y == 0).sum()),
                         "alt_in_resistant": fR, "alt_in_susceptible": fS,
                         "alt_in_resistant_shuffled": pexp, "p_within_genus": pval})
            print(f"{feat:<17s} {drug[:14]:<15s} {int((y==1).sum()):>4} "
                  f"{int((y==0).sum()):>4}   {fR:>10.1%} {fS:>6.1%}"
                  f"   {pexp:>14.1%}  p={pval:.3f}")
    print("\nwhich residue, in resistant vs susceptible strains "
          "(top 4 per position):")
    for _, nt in notes.iterrows():
        feat, wt = nt.feature, nt.wild_type
        for drug in str(nt.drugs).split(";"):
            d = data[(data.analyte_norm == drug) & data[feat].notna()]
            d = d[d[feat].str.isalpha()]
            if len(d) < 30:
                continue
            tab = (pd.crosstab(d[feat], d.label, normalize="columns")
                   .rename(columns={0: "S", 1: "R"}))
            tab = tab.reindex(tab.get("R", tab.iloc[:, 0]).sort_values(
                ascending=False).index).head(4)
            cells = "  ".join(
                f"{r}{'*' if r == wt else ''} R{tab.loc[r].get('R', 0):.0%}"
                f"/S{tab.loc[r].get('S', 0):.0%}" for r in tab.index)
            print(f"  {feat:<16s} {drug[:14]:<15s} {cells}   (* = E. coli)")

    out = pd.DataFrame(rows)
    out.to_csv("results/mutation_association.csv", index=False, float_format="%.4f",
               lineterminator="\n")

    # ---- combined feature matrix for 16 ----
    present = m["X"] > 0
    featcols = [c for c in mut.columns if c not in ("genome", "accession")]
    onehot, names = [], []
    idx = {a: i for i, a in enumerate(m["accession"])}
    rowi = mut.accession.map(idx)
    keep = rowi.notna()
    for c in featcols:
        vals = mut[c].astype('string').fillna('').to_numpy(dtype=str)
        for v in sorted(set(vals[keep.to_numpy()])):
            if v in ("nan", "-", ".") or (vals == v).sum() < MIN_SEEN:
                continue
            col = np.zeros(len(present), np.float32)
            col[rowi[keep].astype(int)] = (vals[keep.to_numpy()] == v).astype(np.float32)
            onehot.append(col)
            names.append(f"{c}={v}")
    M = np.column_stack(onehot) if onehot else np.zeros((len(present), 0), np.float32)
    X = np.hstack([present.astype(np.float32), M])
    np.savez_compressed("data/pfammut_matrix.npz", X=X,
                        pfam=np.array(list(m["pfam"]) + names, dtype=object),
                        bacdive_id=m["bacdive_id"], accession=m["accession"],
                        genome=m["genome"])
    print(f"\nwrote results/mutation_association.csv and data/pfammut_matrix.npz "
          f"({X.shape[0]:,} x {X.shape[1]:,}: {present.shape[1]:,} Pfam + "
          f"{M.shape[1]} mutation columns)")


if __name__ == "__main__":
    main()
