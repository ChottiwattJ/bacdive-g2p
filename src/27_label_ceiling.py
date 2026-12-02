"""Is ~0.40 MCC the models' limit, or the data's? Measure the ceiling.

    python src/27_label_ceiling.py          (g2p env; ~1 min)

Every model we have (Pfam, ESM-2 clusters, their average, attention,
logistic regression) lands at 0.38-0.41 MCC on the closest distance
split. When the model class stops mattering, either the labels or the
features are the limit. This script measures both, without training
anything.

1. REPLICATE DISAGREEMENT. Two strains the model cannot tell apart must
   get the same prediction, so every pair of such strains that carries
   *different* labels costs one of the two. We take all pairs of labelled
   strains for the same drug and bin them by how far apart they are:
   - on the GTDB tree (data/gtdb_distance.npz; distance 0 = the same GTDB
     species), and
   - in Pfam feature space (Jaccard distance on the same presence/absence
     features the models see, 09's >= 1% frequency filter).
   The disagreement rate in the nearest bin is the floor: no model reading
   those features can be right about both members of such a pair.
   Chance for comparison is 2p(1-p), p = the drug's resistant fraction.
   Close pairs also sit inside one clade, which is skewed towards one
   label on its own, so the same bins are recomputed with labels shuffled
   among the strains of each genus (PERM times). The gap between the two
   is the part of the agreement that is finer than genus.

2. LOOKUP LADDER. For each strain, predict the majority label of the
   *other* strains in its group, for groups from phylum down to GTDB
   species, plus the nearest genome in Pfam space (1-NN). Leave-one-out,
   so a singleton group gives no free hit. Fine groups are mostly
   singletons, so the score is reported twice: over all strains (what a
   lookup table of that resolution would actually deliver) and over the
   strains that have a same-group neighbour at all (how informative the
   group is when it is populated), with the coverage alongside. The two
   together separate "the resolution carries no signal" from "we have no
   strain nearby".

3. NOISE-IMPLIED CEILING. If every distance-0 disagreement were
   measurement error (two labels of one true state, each flipped with
   probability e), then d = 2e(1-e), and a model that predicted the true
   state perfectly would still score only the MCC printed here. This is
   the pessimistic end: real strain-to-strain differences in resistance
   are counted as noise, so the true ceiling is at least this.

Writes results/label_ceiling.csv (per drug) and
results/label_ceiling_bins.csv (disagreement by distance bin).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

MIN_FAMILY_FRAC = 0.01                       # as in 09/16
PERM = 20                                    # label shuffles within genus
RANKS = ["phylum", "class", "order", "family", "genus"]
TREE_BINS = [0, 1e-9, 0.01, 0.05, 0.15, 0.25, 0.40, 0.60, np.inf]
JAC_BINS = [0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.01]


def mcc_ceiling(p: float, e: float) -> float:
    """MCC of a model that predicts the true state, against labels flipped
    with probability e, when the true resistant fraction is p."""
    tp, fn = p * (1 - e), p * e
    fp, tn = (1 - p) * e, (1 - p) * (1 - e)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else np.nan


def loo_majority(y: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Leave-one-out majority label within each group; ties and singletons
    fall back to the leave-one-out global majority."""
    n, tot = len(y), int(y.sum())
    out = np.empty(n, int)
    sums = pd.Series(y).groupby(grp).transform("sum").to_numpy()
    cnts = pd.Series(np.ones(n)).groupby(grp).transform("sum").to_numpy()
    pos, cnt = sums - y, cnts - 1                    # others in the group
    gpos, gcnt = tot - y, n - 1                      # others overall
    glob = (gpos * 2 > gcnt).astype(int)
    dec = np.where(cnt > 0, (pos * 2 > cnt).astype(int), glob)
    tie = (cnt > 0) & (pos * 2 == cnt)
    out[:] = np.where(tie, glob, dec)
    return out


def main():
    m = np.load("data/pfam_matrix.npz", allow_pickle=True)
    present = m["X"] > 0
    freq = present.mean(axis=0)
    X = present[:, (freq >= MIN_FAMILY_FRAC) & (freq < 1)]
    row_of = {a: i for i, a in enumerate(m["accession"])}

    g = np.load("data/gtdb_distance.npz", allow_pickle=True)
    assert list(g["accession"]) == list(m["accession"])
    D = g["D"]
    species = pd.Series(g["gtdb_species"]).replace("", np.nan).to_numpy()

    splits = pd.read_csv("results/splits_gtdb.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = (labels.drop(columns=["genus", "family"])
            .merge(splits[["bacdive_id", *RANKS]], on="bacdive_id"))
    data = data[data.accession.isin(row_of)].reset_index(drop=True)
    data["row"] = data.accession.map(row_of)
    data["gtdb_species"] = species[data.row.to_numpy()]
    drugs = sorted(data.analyte_norm.unique())
    print(f"{data.bacdive_id.nunique():,} strains | {len(drugs)} drugs | "
          f"{len(data):,} labels | {X.shape[1]:,} Pfam features", flush=True)

    # Jaccard distance between every pair of genomes, on the model's features
    Xf = X.astype(np.float32)
    inter = Xf @ Xf.T
    sz = Xf.sum(1)
    union = sz[:, None] + sz[None, :] - inter
    J = 1 - inter / np.maximum(union, 1)
    print(f"Pfam Jaccard distance computed for {len(Xf):,} genomes", flush=True)

    # ---- 1. disagreement by distance bin, pooled over the 8 drugs ----
    rng_ = np.random.default_rng(0)
    bin_rows = []
    for name, M, edges in [("gtdb_tree", D, TREE_BINS), ("pfam_jaccard", J, JAC_BINS)]:
        nb = len(edges) - 1
        tot, dis = np.zeros(nb, int), np.zeros(nb, float)
        perm = np.zeros((PERM, nb), float)
        for drug, dd in data.groupby("analyte_norm"):
            r = dd.row.to_numpy()
            y = dd.label.to_numpy().astype(int)
            gen = dd.genus.to_numpy()
            sub = M[np.ix_(r, r)]
            iu = np.triu_indices(len(r), 1)
            d = sub[iu]
            ok = np.isfinite(d)
            idx = np.digitize(d[ok], edges[1:], right=True)
            tot += np.bincount(idx, minlength=nb)[:nb]
            dis += np.bincount(idx, weights=(y[iu[0]] != y[iu[1]])[ok], minlength=nb)[:nb]
            order = np.argsort(gen, kind="stable")             # shuffle within genus
            starts = np.flatnonzero(np.r_[True, gen[order][1:] != gen[order][:-1]])
            blocks = np.split(order, starts[1:])
            for k in range(PERM):
                ys = y.copy()
                for b in blocks:
                    ys[b] = y[rng_.permutation(b)]
                perm[k] += np.bincount(idx, weights=(ys[iu[0]] != ys[iu[1]])[ok],
                                       minlength=nb)[:nb]
        for i in range(nb):
            if tot[i]:
                bin_rows.append({"space": name, "lo": edges[i], "hi": edges[i + 1],
                                 "pairs": int(tot[i]),
                                 "disagree": float(dis[i] / tot[i]),
                                 "disagree_shuffled_in_genus": float(perm[:, i].mean() / tot[i])})
    bins = pd.DataFrame(bin_rows)
    chance = float(np.mean([2 * p * (1 - p) for p in
                            data.groupby("analyte_norm").label.mean()]))
    print(f"\nhow often do two strains with labels for the same drug disagree? "
          f"(chance {chance:.0%})")
    for space, b in bins.groupby("space", sort=False):
        lab = ("GTDB tree distance" if space == "gtdb_tree"
               else "Pfam Jaccard distance (what the models see)")
        print(f"\n  by {lab}:")
        for _, r in b.iterrows():
            rr = ("identical / same species" if r.hi <= 1e-9
                  else f"{r.lo:g} - {r.hi:g}".replace("inf", "oo"))
            print(f"    {rr:>26s}  {r.pairs:>9,} pairs  disagree {r.disagree:5.1%}"
                  f"   (labels shuffled within genus: "
                  f"{r.disagree_shuffled_in_genus:5.1%})")

    # ---- 2. oracle ladder ----
    rows = []
    nn = np.argsort(J + np.eye(len(J)) * 9, axis=1)[:, 0]     # closest other genome
    for drug, dd in data.groupby("analyte_norm"):
        y = dd.label.to_numpy().astype(int)
        r = dd.row.to_numpy()
        rec = {"drug": drug, "n": len(y), "resistant": float(y.mean())}
        for lvl in [*RANKS, "gtdb_species"]:
            grp = dd[lvl].fillna("?").to_numpy()
            pred = loo_majority(y, grp)
            cov = pd.Series(np.ones(len(y))).groupby(grp).transform("sum").to_numpy() > 1
            rec[f"lookup_{lvl}"] = matthews_corrcoef(y, pred)
            rec[f"lookup_{lvl}_covered"] = (matthews_corrcoef(y[cov], pred[cov])
                                            if cov.sum() > 1 and len(set(y[cov])) > 1
                                            else np.nan)
            rec[f"cover_{lvl}"] = float(cov.mean())
        lab_of = dict(zip(r, y))                               # 1-NN in Pfam space
        cov = np.array([nn[i] in lab_of for i in r])
        pred = np.array([lab_of.get(nn[i], int(y.mean() > .5)) for i in r])
        rec["lookup_pfam_1nn"] = matthews_corrcoef(y, pred)
        rec["lookup_pfam_1nn_covered"] = matthews_corrcoef(y[cov], pred[cov])
        rec["cover_pfam_1nn"] = float(cov.mean())

        # ---- 3. noise-implied ceiling from same-species pairs ----
        sub = D[np.ix_(r, r)]
        iu = np.triu_indices(len(r), 1)
        same = sub[iu] <= 1e-9
        d = float((y[iu[0]] != y[iu[1]])[same].mean()) if same.any() else np.nan
        rec["same_species_pairs"] = int(same.sum())
        rec["same_species_disagree"] = d
        e = (1 - np.sqrt(max(1 - 2 * d, 0))) / 2 if np.isfinite(d) else np.nan
        rec["implied_label_noise"] = float(e) if np.isfinite(d) else np.nan
        rec["mcc_ceiling_if_all_noise"] = (mcc_ceiling(float(y.mean()), e)
                                           if np.isfinite(d) else np.nan)
        rows.append(rec)
    out = pd.DataFrame(rows)

    print("\nlookup: predict the majority label of the OTHER strains in the same group "
          "(leave-one-out).\nmean MCC over the 8 drugs:")
    print(f"  {'group':<22s} {'all strains':>12s} {'has a neighbour':>16s} {'coverage':>9s}")
    for lvl in [*RANKS, "gtdb_species", "pfam_1nn"]:
        name = {"gtdb_species": "GTDB species", "pfam_1nn": "nearest genome (Pfam)"}.get(
            lvl, lvl)
        print(f"  {name:<22s} {out[f'lookup_{lvl}'].mean():12.2f} "
              f"{out[f'lookup_{lvl}_covered'].mean():16.2f} "
              f"{out[f'cover_{lvl}'].mean():8.0%}")

    # pooled over the 8 drugs, strains that have a same-group neighbour, with a
    # bootstrap over groups (the per-drug numbers rest on very few strains)
    print("\npooled over the 8 drugs, strains that have a same-group neighbour "
          "[95% bootstrap over groups]:")
    for lvl in [*RANKS, "gtdb_species"]:
        yy, pp, gg = [], [], []
        for drug, dd in data.groupby("analyte_norm"):
            y = dd.label.to_numpy().astype(int)
            grp = dd[lvl].fillna("?").to_numpy()
            cov = pd.Series(np.ones(len(y))).groupby(grp).transform("sum").to_numpy() > 1
            yy.append(y[cov]); pp.append(loo_majority(y, grp)[cov]); gg.append(grp[cov])
        y, p = np.concatenate(yy), np.concatenate(pp)
        gl = pd.factorize(np.concatenate(gg))[0]
        idx = [np.flatnonzero(gl == k) for k in range(gl.max() + 1)]
        bs = []
        for _ in range(1000):
            take = np.concatenate([idx[k] for k in rng_.integers(0, len(idx), len(idx))])
            if len(set(y[take])) > 1 and len(set(p[take])) > 1:
                bs.append(matthews_corrcoef(y[take], p[take]))
        lo, hi = np.quantile(bs, [.025, .975])
        print(f"  {lvl:<14s} {len(y):>5,} strains, {len(idx):>4,} groups   "
              f"MCC {matthews_corrcoef(y, p):.2f} [{lo:.2f}, {hi:.2f}]")

    print("\nif every same-species disagreement were measurement error:")
    print(f"  same-species pairs {int(out.same_species_pairs.sum()):,}, "
          f"disagree {float((out.same_species_disagree * out.same_species_pairs).sum() / out.same_species_pairs.sum()):.1%}"
          f" -> implied label noise {out.implied_label_noise.mean():.1%} per label")
    print(f"  a model that predicted the true state perfectly would score "
          f"MCC {out.mcc_ceiling_if_all_noise.mean():.2f} "
          f"(range {out.mcc_ceiling_if_all_noise.min():.2f}-"
          f"{out.mcc_ceiling_if_all_noise.max():.2f})")

    print("\nper drug:")
    show = out.set_index("drug")[["n", "resistant", "lookup_genus",
                                  "lookup_gtdb_species_covered", "cover_gtdb_species",
                                  "lookup_pfam_1nn", "same_species_pairs",
                                  "same_species_disagree", "mcc_ceiling_if_all_noise"]]
    show.index = [d[:15] for d in show.index]
    print(show.to_string(float_format=lambda v: f"{v:.2f}"))

    out.to_csv("results/label_ceiling.csv", index=False, float_format="%.4f",
               lineterminator="\n")
    bins.to_csv("results/label_ceiling_bins.csv", index=False, float_format="%.4f",
                lineterminator="\n")
    print("\nwrote results/label_ceiling.csv and label_ceiling_bins.csv")


if __name__ == "__main__":
    main()
