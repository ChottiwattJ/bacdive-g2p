"""Train the final AMR model on every labelled strain and save it for predict.py.

Run in the esm environment (torch, GPU):

    python src/17_train_final.py                    # Pfam features (default)

Model: the multi-task network of 16 (same settings), Pfam presence as in 09,
trained on every antibiotic with >= 30 labels (63 outputs, 2,488 strains;
16 --all-drugs 30). Chosen by a rule fixed in advance: best mean MCC over
the 8 drugs on the family split among six candidates (NOTES.md step 8);
the candidates were within ~0.02 of each other. 5 seeds; held-out
stopping groups are genera, the closest match to "a genome from a genus
we have not seen".

Writes data/models/amr_<features>.npz with everything predict.py needs,
so prediction runs in the g2p env without torch:
- W1_s, b1_s, W2_s, b2_s   network weights per seed s (float32)
- features                 the Pfam families used, in input order
- drugs, out_index        the 8 tested drugs and their positions among the
                           network's outputs (all_outputs: every antibiotic
                           it was trained on; only the 8 were tested)
- cv_mcc_genus/family      per-drug MCC of this model in the fold tests
                           (how far to trust each drug)
- ref_*                    the 2,488 training genomes for the nearest-
                           relative lookup: packed presence bits,
                           accession, species, genus, family, and lab
                           labels (1 R / 0 S / -1 untested) per drug
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
mtl = importlib.import_module("16_multitask_nn")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", default="pfam")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--all-drugs", type=int, default=30, metavar="MIN",
                    help="also train on every antibiotic with >= MIN labels, as in "
                         "16 --all-drugs (default 30, the chosen model); 0 = the 8 "
                         "drugs only")
    args = ap.parse_args()

    m = np.load(f"data/{args.features}_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    keep = (freq >= mtl.MIN_FAMILY_FRAC) & (freq < 1)
    X_all = present[:, keep]
    row_of = {a: i for i, a in enumerate(m["accession"])}

    splits = pd.read_csv("results/splits_amr.csv")
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels.drop(columns=["genus", "family"]).merge(
        splits[["bacdive_id", "genus", "family"]], on="bacdive_id")
    data = data[data.accession.isin(row_of)]
    targets = sorted(data.analyte_norm.unique())          # the 8 tested drugs
    target_data = data
    if args.all_drugs:
        pooled = pd.read_parquet("data/dataset_antibiotic_pooled.parquet")
        pooled = pooled[pooled.accession.isin(row_of)]
        n_lab = pooled.analyte_norm.value_counts()
        extra = sorted(set(n_lab[n_lab >= args.all_drugs].index) - set(targets))
        pooled = pooled[pooled.analyte_norm.isin(extra)].drop(columns=["genus", "family"])
        pooled = pooled.merge(splits[["bacdive_id", "genus", "family"]], on="bacdive_id")
        data = pd.concat([data, pooled[data.columns]], ignore_index=True)
    drugs = sorted(data.analyte_norm.unique())
    out_index = np.array([drugs.index(d) for d in targets])
    strains = (data.drop_duplicates("bacdive_id").set_index("bacdive_id")
               [["accession", "genus"]].sort_index())
    Y = (data.pivot(index="bacdive_id", columns="analyte_norm", values="label")
         .reindex(index=strains.index, columns=drugs).astype(float).to_numpy(np.float32))
    X = torch.from_numpy(X_all[strains.accession.map(row_of).to_numpy()]
                         .astype(np.float32)).to(mtl.DEV)
    Yt = torch.from_numpy(Y.copy()).to(mtl.DEV)
    grp = strains.genus.astype(str).to_numpy()
    print(f"training on {len(strains):,} strains, {keep.sum():,} Pfam features, "
          f"{len(drugs)} drugs, {args.seeds} seeds", flush=True)

    out, probs = {}, []
    for s in range(args.seeds):
        net = mtl.fit_predict(X, Yt, grp, None, s)
        lin = [l for l in net if isinstance(l, torch.nn.Linear)]
        out[f"W1_{s}"] = lin[0].weight.detach().T.cpu().numpy()
        out[f"b1_{s}"] = lin[0].bias.detach().cpu().numpy()
        out[f"W2_{s}"] = lin[1].weight.detach().T.cpu().numpy()
        out[f"b2_{s}"] = lin[1].bias.detach().cpu().numpy()
        # self-check: the exported weights, used as predict.py uses them
        # (x @ W1 + b1, ReLU, @ W2 + b2, sigmoid), give the network's own
        # output. Done in torch: numpy matmul next to torch crashes here
        # (two OpenMP runtimes); predict.py repeats the check in numpy.
        with torch.no_grad():
            pt = torch.sigmoid(net(X[:50]))
            w = {k: torch.from_numpy(out[f"{k}_{s}"]).to(mtl.DEV)
                 for k in ("W1", "b1", "W2", "b2")}
            pn = torch.sigmoid(torch.relu(X[:50] @ w["W1"] + w["b1"]) @ w["W2"] + w["b2"])
        assert (pt - pn).abs().max() < 1e-4, (pt - pn).abs().max()
        probs.append(pt.cpu().numpy())
        print(f"  seed {s}: best epoch {mtl.BEST_EPOCHS[-1]}, exported weights match",
              flush=True)

    cv = pd.read_csv(f"results/baseline_mtl_all_{args.features}_amr_all{args.all_drugs}_folds.csv"
                     if args.all_drugs else
                     f"results/baseline_mtl_{args.features}_amr_folds.csv")
    cvm = cv.groupby(["split", "drug"]).mcc.mean()
    extra = {}
    if args.all_drugs:
        # every output antibiotic (predict.py --all): tested MCC from
        # 16 --all-drugs --score-all, number of training labels, and the
        # reference genomes' lab labels
        tag = f"amr_all{args.all_drugs}_scoreall"
        cva = pd.read_csv(f"results/baseline_mtl_all_{args.features}_{tag}_folds.csv"
                          ).groupby(["split", "drug"]).mcc.mean()
        n_lab = data.analyte_norm.value_counts()
        extra = {"all_cv_mcc_genus": np.array([cva["genus", d] for d in drugs]),
                 "all_cv_mcc_family": np.array([cva["family", d] for d in drugs]),
                 "all_n_labels": np.array([n_lab[d] for d in drugs])}
    if args.features != "pfam" and args.all_drugs:
        # predict.py --esm averages this network with the Pfam one: store the
        # tested MCC of that average (out-of-fold probabilities from 16)
        o = pd.read_parquet(f"data/oof_mtl_all_pfam_{tag}.parquet").merge(
            pd.read_parquet(f"data/oof_mtl_all_{args.features}_{tag}.parquet"),
            on=["bacdive_id", "drug", "split", "label"])
        sp = splits.set_index("bacdive_id")
        o["fold"] = [sp.at[b, f"fold_{s_}"] for b, s_ in zip(o.bacdive_id, o.split)]
        o["pred"] = ((o.prob_x + o.prob_y) / 2 > 0.5).astype(int)
        ens = o.groupby(["split", "drug", "fold"]).apply(
            lambda g: mtl.mcc(g.label.to_numpy(), g.pred.to_numpy()),
            include_groups=False).groupby(["split", "drug"]).mean()
        extra |= {"cv_mcc_genus_avg": np.array([ens["genus", d] for d in targets]),
                  "cv_mcc_family_avg": np.array([ens["family", d] for d in targets]),
                  "all_cv_mcc_genus_avg": np.array([ens["genus", d] for d in drugs]),
                  "all_cv_mcc_family_avg": np.array([ens["family", d] for d in drugs])}

    # reference genomes for nearest relatives (all 2,488, labels where known)
    pooled = pd.read_parquet("data/dataset_antibiotic_pooled.parquet")
    meta = (pooled.drop_duplicates("accession").set_index("accession")
            [["species"]])
    tax = splits.set_index("accession")[["genus", "family"]]
    acc = m["accession"]
    lab = (target_data.pivot(index="accession", columns="analyte_norm", values="label")
           .reindex(index=acc, columns=targets))
    ref_lab = lab.astype(float).fillna(-1).to_numpy(np.int8)
    if args.all_drugs:
        extra["all_ref_labels"] = (
            data.pivot(index="accession", columns="analyte_norm", values="label")
            .reindex(index=acc, columns=drugs).astype(float).fillna(-1).to_numpy(np.int8))

    path = Path("data/models") / f"amr_{args.features}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **out, n_seeds=args.seeds,
        features=m["pfam" if "pfam" in m.files else "cluster"][keep], drugs=np.array(targets), out_index=out_index,
        all_outputs=np.array(drugs),
        cv_mcc_genus=np.array([cvm["genus", d] for d in targets]),
        cv_mcc_family=np.array([cvm["family", d] for d in targets]),
        ref_bits=np.packbits(X_all, axis=1), ref_n_features=keep.sum(),
        ref_accession=acc,
        ref_species=meta.reindex(acc).species.fillna("?").to_numpy(str),
        ref_genus=tax.reindex(acc).genus.fillna("?").to_numpy(str),
        ref_family=tax.reindex(acc).family.fillna("?").to_numpy(str),
        ref_labels=ref_lab,
        check_accession=strains.accession.to_numpy(str)[:50],
        check_prob=np.mean(probs, axis=0), **extra)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
