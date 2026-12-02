"""One neural network that predicts all 8 drugs at once (multi-task).

Run in the esm environment (needs torch; uses the GPU if there is one):

    python src/16_multitask_nn.py --features esm_k20000
    python src/16_multitask_nn.py --features pfam
    python src/16_multitask_nn.py --features esm_k20000 --seeds 1 --splits fold_random   # quick test

Why: per drug there are only ~600-1,400 strains with a genome, few for a
neural network. One network shared by all drugs learns its hidden layer
from every strain with any drug result (2,244), and drugs that share
mechanisms (efflux, outer membrane, ...) can help each other.

Inputs and features exactly as in 09: data/<features>_matrix.npz, presence
of the families / clusters found in >= 1% of genomes and not in all;
results/splits_amr.csv; data/dataset_antibiotic.parquet. Folds are per
strain (the same for every drug), so each outer fold is trained once for
all drugs and scored per drug on that drug's test strains, i.e. on
exactly the same test sets as 09.

Settings, fixed in advance (no tuning):
- network: input dropout 0.2 -> 256 ReLU units -> dropout 0.5 -> 8 outputs
- loss: binary cross-entropy per drug, only for drugs the strain was
  tested on, classes weighted as sklearn's class_weight="balanced"
  (per drug, from the training strains)
- AdamW, lr 1e-3, weight decay 1e-2, batches of 128 strains
  (--lr 1e-4 is a sensitivity check, added after seeing that with 1e-3 the
  held-out loss is lowest after only ~1-8 epochs; chosen from that, not
  from test scores)
- stopping: 15% of the training GROUPS are held out (strains for the
  random split, genera for the genus split, families for the family
  split, so the hold-out mimics the outer test); training stops after
  20 epochs without improvement in held-out loss (max 300), and the best
  epoch is kept
- 5 seeds (each with its own hold-out); predicted probabilities averaged;
  resistant if > 0.5

--single is the control: the same network and settings, but one network
per drug, trained only on that drug's strains (model "stl"). If "mtl"
beats "stl", the gain comes from sharing across drugs, not from using a
neural network or from averaging 5 seeds.

--all-drugs MIN adds every other antibiotic with >= MIN labels as extra
outputs (more labels, 244 more strains), still scored on the 8 drugs.

Writes results/baseline_mtl_<features>_amr.csv (out-of-fold MCC and
balanced accuracy) and results/baseline_mtl_<features>_amr_folds.csv
(MCC per fold, same layout as 09), and prints a fold-by-fold comparison
with the logreg on the same features and with the best taxonomy reference.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

MIN_FAMILY_FRAC = 0.01                      # as in 09
SPLITS = ["fold_random", "fold_genus", "fold_family"]
GROUP_OF = {"fold_random": "bacdive_id", "fold_genus": "genus", "fold_family": "family"}
HIDDEN, DROP_IN, DROP_HID = 256, 0.2, 0.5
LR, WD, BATCH = 1e-3, 1e-2, 128
MAX_EPOCHS, PATIENCE, HOLDOUT = 300, 20, 0.15
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BEST_EPOCHS: list[int] = []          # best epoch of every network, for the report


def mcc(y: np.ndarray, p: np.ndarray) -> float:
    """Matthews correlation; 0 when undefined (as sklearn)."""
    tp = float(((y == 1) & (p == 1)).sum()); tn = float(((y == 0) & (p == 0)).sum())
    fp = float(((y == 0) & (p == 1)).sum()); fn = float(((y == 1) & (p == 0)).sum())
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def balanced_acc(y, p):
    return np.mean([(p[y == c] == c).mean() for c in (0, 1) if (y == c).any()])


def fit_predict(Xtr, Ytr, gtr, Xte, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = np.unique(gtr)
    va = np.isin(gtr, rng.choice(groups, max(1, round(HOLDOUT * len(groups))),
                                 replace=False))
    Xf, Yf = Xtr[~va], Ytr[~va]
    Xv, Yv = Xtr[va], Ytr[va]
    # weights from the strains the network learns from, for both parts
    has, pos = ~torch.isnan(Yf), torch.nan_to_num(Yf, 0).sum(0)
    n = has.sum(0)
    w1, w0 = n / (2 * pos.clamp(min=1)), n / (2 * (n - pos).clamp(min=1))

    def weights(Y):
        h = ~torch.isnan(Y); Yz = torch.nan_to_num(Y, 0)
        return torch.where(h, Yz * w1 + (1 - Yz) * w0, torch.zeros_like(Yz)), Yz

    Wf, Yfz = weights(Yf)
    Wv, Yvz = weights(Yv)
    model = nn.Sequential(nn.Dropout(DROP_IN), nn.Linear(Xtr.shape[1], HIDDEN), nn.ReLU(),
                          nn.Dropout(DROP_HID), nn.Linear(HIDDEN, Ytr.shape[1])).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss_of(X, Yz, W):
        return (bce(model(X), Yz) * W).sum() / W.sum()

    best, best_state, wait = float("inf"), None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xf), generator=g).split(BATCH):
            idx = idx.to(DEV)
            if Wf[idx].sum() == 0:
                continue
            opt.zero_grad()
            loss_of(Xf[idx], Yfz[idx], Wf[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_of(Xv, Yvz, Wv).item() if Wv.sum() > 0 else 0.0
        if v < best - 1e-4:
            best, wait, best_epoch = v, 0, epoch + 1
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    BEST_EPOCHS.append(best_epoch)
    model.eval()
    if Xte is None:                       # 17_train_final: keep the network
        return model
    with torch.no_grad():
        return torch.sigmoid(model(Xte)).cpu().numpy()


def main():
    global LR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", default="esm_k20000")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--labels", default="data/dataset_antibiotic.parquet",
                    help="label table; _pooled.parquet beside it is used "
                         "for --all-drugs")
    ap.add_argument("--splits-file", default="results/splits_amr.csv",
                    help="fold table; e.g. results/splits_gtdb.csv (21) with "
                         "--splits fold_d005 ...; the inner hold-out then groups by "
                         "the matching cluster_<t> column")
    ap.add_argument("--lr", type=float, default=LR,
                    help="learning rate; anything but the default is a sensitivity "
                         "check and gets _lr<value> in the output names")
    ap.add_argument("--single", action="store_true",
                    help="control: the same network trained on one drug at a time "
                         "(only that drug's strains, 1 output); model name 'stl'")
    ap.add_argument("--all-drugs", type=int, default=None, metavar="MIN",
                    help="also train on every other antibiotic with >= MIN labels "
                         "(data/dataset_antibiotic_pooled.parquet) as extra outputs; "
                         "still scored on the 8 drugs only; model name 'mtl_all'")
    ap.add_argument("--score-all", action="store_true",
                    help="with --all-drugs: score every antibiotic, not just the 8 "
                         "(training is unchanged; _scoreall in output names)")
    ap.add_argument("--tag", default="", help="suffix for output files (tests)")
    args = ap.parse_args()
    LR = args.lr
    name = "stl" if args.single else "mtl_all" if args.all_drugs else "mtl"
    if args.lr != 1e-3:
        args.tag = f"_lr{args.lr:g}{args.tag}"

    m = np.load(f"data/{args.features}_matrix.npz")
    present = m["X"] > 0
    freq = present.mean(axis=0)
    keep = (freq >= MIN_FAMILY_FRAC) & (freq < 1)
    X_all = present[:, keep].astype(np.float32)
    row_of = {a: i for i, a in enumerate(m["accession"])}

    splits = pd.read_csv(args.splits_file)
    group_of = {s: GROUP_OF.get(s, f"cluster_{s.removeprefix('fold_')}")
                for s in args.splits}
    cols = list(dict.fromkeys(["genus", "family", *args.splits,
                               *[g for g in group_of.values() if g != "bacdive_id"]]))
    labels = pd.read_parquet(args.labels)
    data = labels.drop(columns=["genus", "family"]).merge(
        splits[["bacdive_id", *cols]], on="bacdive_id")
    data = data[data.accession.isin(row_of)]
    targets = sorted(data.analyte_norm.unique())          # the 8 scored drugs
    if args.all_drugs:
        pooled = pd.read_parquet(
            "data/dataset_antibiotic_pooled.parquet"
            if args.labels == "data/dataset_antibiotic.parquet"
            else args.labels.replace(".parquet", "_pooled.parquet"))
        pooled = pooled[pooled.accession.isin(row_of)]
        # the 8 drugs must carry the same labels in both tables
        chk = data.merge(pooled, on=["bacdive_id", "analyte_norm"], suffixes=("", "_p"))
        assert len(chk) == len(data) and (chk.label == chk.label_p).all()
        n_lab = pooled.analyte_norm.value_counts()
        extra = sorted(set(n_lab[n_lab >= args.all_drugs].index) - set(targets))
        pooled = pooled[pooled.analyte_norm.isin(extra)].drop(columns=["genus", "family"])
        pooled = pooled.merge(splits[["bacdive_id", *cols]], on="bacdive_id")
        data = pd.concat([data, pooled[data.columns]], ignore_index=True)
        args.tag = f"_all{args.all_drugs}{args.tag}"
    drugs = sorted(data.analyte_norm.unique())
    score = [drugs.index(d) for d in targets]
    if args.score_all:
        if not args.all_drugs:
            sys.exit("--score-all needs --all-drugs")
        score = list(range(len(drugs)))
        args.tag = f"{args.tag}_scoreall"
    strains = (data.drop_duplicates("bacdive_id").set_index("bacdive_id")
               [["accession", *cols]].sort_index())
    Y = (data.pivot(index="bacdive_id", columns="analyte_norm", values="label")
         .reindex(index=strains.index, columns=drugs).astype(float).to_numpy(np.float32))
    X = torch.from_numpy(X_all[strains.accession.map(row_of).to_numpy()]).to(DEV)
    Yt = torch.from_numpy(Y).to(DEV)
    print(f"{args.features}: {keep.sum():,} features | {len(strains):,} strains | "
          f"{len(drugs)} drugs | {(~np.isnan(Y)).sum():,} labels | device {DEV}",
          flush=True)

    fold_rows, results, oof = [], [], []
    t0 = time.time()
    for split in args.splits:
        grp = strains.reset_index()[group_of[split]].astype(str).to_numpy()
        fold = strains[split].to_numpy()
        prob = np.full(Y.shape, np.nan, np.float32)
        for k in sorted(np.unique(fold)):
            te = fold == k
            tr = ~te
            if args.single:
                for j in range(len(drugs)):
                    t = tr & ~np.isnan(Y[:, j])
                    prob[te, j] = np.mean([fit_predict(X[t], Yt[t, j:j + 1], grp[t],
                                                       X[te], s)[:, 0]
                                           for s in range(args.seeds)], axis=0)
            else:
                prob[te] = np.mean([fit_predict(X[tr], Yt[tr], grp[tr], X[te], s)
                                    for s in range(args.seeds)], axis=0)
            for j in score:
                drug = drugs[j]
                lab = te & ~np.isnan(Y[:, j])
                fold_rows.append({"drug": drug, "split": split.removeprefix("fold_"),
                                  "model": name, "fold": int(k),
                                  "mcc": mcc(Y[lab, j].astype(int),
                                             (prob[lab, j] > 0.5).astype(int))})
            print(f"  {split} fold {k} done ({time.time() - t0:.0f} s) | best epoch of "
                  f"the last networks: {BEST_EPOCHS[-args.seeds:]}", flush=True)
        for j in score:
            drug = drugs[j]
            lab = ~np.isnan(Y[:, j])
            oof.append(pd.DataFrame({"bacdive_id": strains.index[lab], "drug": drug,
                                     "split": split.removeprefix("fold_"),
                                     "label": Y[lab, j].astype(int),
                                     "prob": prob[lab, j]}))
            y, p = Y[lab, j].astype(int), (prob[lab, j] > 0.5).astype(int)
            results.append({"drug": drug, "split": split.removeprefix("fold_"),
                            "model": name, "n": len(y), "n_resistant": int(y.sum()),
                            "mcc": mcc(y, p), "balanced_acc": balanced_acc(y, p)})

    tag = f"{name}_{args.features}_amr{args.tag}"
    print(f"best epoch over all {len(BEST_EPOCHS)} networks: median "
          f"{np.median(BEST_EPOCHS):.0f}, range {min(BEST_EPOCHS)}-{max(BEST_EPOCHS)}")
    pd.DataFrame(results).to_csv(f"results/baseline_{tag}.csv", index=False,
                                 float_format="%.3f", lineterminator="\n")
    pd.concat(oof).to_parquet(f"data/oof_{tag}.parquet", index=False)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(f"results/baseline_{tag}_folds.csv", index=False,
                 float_format="%.3f", lineterminator="\n")

    if args.splits_file != "results/splits_amr.csv":
        print(f"\nwrote results/baseline_{tag}.csv, ..._folds.csv and data/oof_{tag}.parquet"
              f" ({time.time() - t0:.0f} s); comparison is in 22 for these splits")
        return
    # fold by fold: vs logreg on the same features, vs best taxonomy reference
    key = ["split", "drug", "fold"]
    lr = pd.read_csv(f"results/baseline_{args.features}_amr_folds.csv")
    tax = pd.concat([lr[lr.model == "taxonomy"],
                     pd.read_csv("results/baseline_taxonomy_trained_folds.csv")])
    best_tax = tax.pivot_table(index=key, columns="model", values="mcc").max(axis=1)
    t = pd.DataFrame({
        "mtl": folds.set_index(key).mcc,
        "logreg": lr[lr.model == "logreg"].set_index(key).mcc,
        "tax": best_tax}).dropna()
    for split in [s.removeprefix("fold_") for s in args.splits]:
        g = t.loc[split]
        by = g.groupby(level="drug")
        out = pd.DataFrame({
            "best tax": by.tax.mean(), "logreg": by.logreg.mean(), name: by.mtl.mean(),
            f"{name} won/tax": by.apply(lambda d: int((d.mtl > d.tax).sum())),
            f"{name} won/logreg": by.apply(lambda d: int((d.mtl > d.logreg).sum()))})
        print(f"\n{split} split ({args.features}): mean MCC over folds, folds won (of 5)\n"
              + out.round(2).rename(index=lambda i: i[:15]).to_string())
    print(f"\nwrote results/baseline_{tag}.csv and ..._folds.csv "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
