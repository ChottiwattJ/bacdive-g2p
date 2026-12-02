"""Attention network on every protein of a genome (no k-means).

    python src/25_attention_mil.py                                 (esm env, GPU)
    python src/25_attention_mil.py --seeds 1 --max-folds 1 --tag _test   # timing
    python src/25_attention_mil.py --final                         # for 26 (interpretation)

Why (CJ, 2026-12-02): the ESM-2 features in 14-16 squeeze each protein into
one k-means cluster and each genome into yes/no per cluster; the groups
were drawn without knowing about resistance. Here the network reads every
protein's ESM-2 fingerprint (256 PCA numbers, 24) and learns, per drug,
which proteins to look at ("attention-based multiple-instance learning",
gated attention as in Ilse et al. 2018).

Network (per genome, all proteins at once):
- each protein: dropout 0.2 -> 256 -> 128 ReLU                  (shared)
- attention score per protein and drug: w . (tanh(V h) * sigmoid(U h)),
  64 units, one score per drug (63 drugs)
- per drug: softmax of the scores over the genome's proteins; summary =
  weighted average of the proteins' 128 numbers -> dropout 0.5 -> P(R)
Training, fixed before any test score was seen, as in 16 where it applies:
- the same strains, drugs (8 scored + every antibiotic with >= 30 labels
  as extra outputs), labels, class weights and folds as
  16 --all-drugs 30 --splits-file results/splits_gtdb.csv
- inner hold-out: 15% of the training clusters (cluster_<t>, like 16)
- AdamW, lr 2e-4, weight decay 1e-2, 16 genomes per batch
- stop after 10 epochs without improvement in hold-out loss (max 100;
  patience 10 instead of 16's 20 because epochs cost more here and 16's
  best epochs were 1-11), keep the best epoch
- 5 seeds averaged; resistant if P > 0.5
- GPU throttled (gpu_throttle.py: busy ~half the time, pause above 72 C)

Writes data/oof_attn_esm_amr_all30_gtdb<tag>.parquet (same layout as 16's
oof files) and results/baseline_attn_esm_amr_all30_gtdb<tag>.csv.
--final trains on all strains (5 seeds) and writes, for the 8 scored drugs,
the 20 most-attended proteins of every genome: data/attn_top.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from gpu_throttle import Throttle  # noqa: E402

MODEL = "esm2_t33_650M_UR50D"
SPLITS = ["fold_d005", "fold_d015", "fold_d025", "fold_d040"]
D_IN, HIDDEN, ATT = 256, 128, 64
DROP_IN, DROP_HID = 0.2, 0.5
LR, WD, BATCH = 2e-4, 1e-2, 16
MAX_EPOCHS, PATIENCE, HOLDOUT = 100, 10, 0.15
MIN_LABELS = 30
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
BEST_EPOCHS: list[int] = []
TH = Throttle(duty=0.5)


def mcc(y, p):
    tp = float(((y == 1) & (p == 1)).sum()); tn = float(((y == 0) & (p == 0)).sum())
    fp = float(((y == 0) & (p == 1)).sum()); fn = float(((y == 1) & (p == 0)).sum())
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


class Bags:
    """The proteins of every strain's genome, on the GPU."""

    def __init__(self, E, P, off, cnt):
        self.E, self.P, self.off, self.cnt = E, P, off, cnt

    def batch(self, b):
        c = self.cnt[b]
        L = int(c.max())
        ar = torch.arange(L, device=DEV)
        mask = ar[None, :] < c[:, None]
        pos = torch.where(mask, self.off[b][:, None] + ar[None, :], self.off[b][:, None])
        return self.E[self.P[pos]].float(), mask, pos


class AttnMIL(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.enc = nn.Sequential(nn.Dropout(DROP_IN), nn.Linear(D_IN, HIDDEN), nn.ReLU())
        self.V, self.U = nn.Linear(HIDDEN, ATT), nn.Linear(HIDDEN, ATT)
        self.w = nn.Linear(ATT, n_out)
        self.drop = nn.Dropout(DROP_HID)
        self.out_w = nn.Parameter(torch.randn(n_out, HIDDEN) / HIDDEN ** 0.5)
        self.out_b = nn.Parameter(torch.zeros(n_out))

    def forward(self, x, mask, attn=False):
        h = self.enc(x)                                            # B L H
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))  # B L D
        a = a.masked_fill(~mask[..., None], float("-inf")).softmax(dim=1)
        z = self.drop(torch.einsum("bld,blh->bdh", a, h))          # B D H
        logit = (z * self.out_w).sum(-1) + self.out_b              # B D
        return (logit, a) if attn else logit


def class_weights(Yf):
    has, pos = ~torch.isnan(Yf), torch.nan_to_num(Yf, 0).sum(0)
    n = has.sum(0)
    return n / (2 * pos.clamp(min=1)), n / (2 * (n - pos).clamp(min=1))


def weights(Y, w1, w0):
    h = ~torch.isnan(Y); Yz = torch.nan_to_num(Y, 0)
    return torch.where(h, Yz * w1 + (1 - Yz) * w0, torch.zeros_like(Yz)), Yz


def predict(model, bags, idx, attn=False):
    model.eval()
    out, att = [], []
    with torch.no_grad():
        for b in torch.as_tensor(idx, device=DEV).split(BATCH):
            x, mask, pos = bags.batch(b)
            if attn:
                lg, a = model(x, mask, attn=True)
                att.append((a, mask, pos))
            else:
                lg = model(x, mask)
            out.append(torch.sigmoid(lg))
    p = torch.cat(out)
    return (p, att) if attn else p


def fit(bags, Y, tr, grp, seed):
    """Train on strains tr (numpy index); returns the best model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = np.unique(grp[tr])
    va_groups = rng.choice(groups, max(1, round(HOLDOUT * len(groups))), replace=False)
    va = tr[np.isin(grp[tr], va_groups)]
    fi = tr[~np.isin(grp[tr], va_groups)]
    w1, w0 = class_weights(Y[fi])
    Wf, Yfz = weights(Y, w1, w0)                     # weights for every strain
    model = AttnMIL(Y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    va_t = torch.as_tensor(va, device=DEV)

    def val_loss():
        p = predict(model, bags, va).clamp(1e-6, 1 - 1e-6)
        W, Yz = Wf[va_t], Yfz[va_t]
        return float((-(Yz * p.log() + (1 - Yz) * (1 - p).log()) * W).sum() / W.sum())

    best, best_state, wait, best_epoch = float("inf"), None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        model.train()
        for bi in torch.as_tensor(fi)[torch.randperm(len(fi), generator=g)].split(BATCH):
            b = bi.to(DEV)
            if Wf[b].sum() == 0:
                continue
            with TH:
                x, mask, _ = bags.batch(b)
                opt.zero_grad()
                loss = (bce(model(x, mask), Yfz[b]) * Wf[b]).sum() / Wf[b].sum()
                loss.backward()
                opt.step()
        v = val_loss()
        if v < best - 1e-4:
            best, wait, best_epoch = v, 0, epoch + 1
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    BEST_EPOCHS.append(best_epoch)
    return model


def load(splits_file, splits):
    """Strains, labels and protein bags exactly as 16 --all-drugs 30."""
    m = np.load("data/esm_k20000_matrix.npz")
    genome_of = dict(zip(m["accession"], m["genome"]))
    split_tab = pd.read_csv(splits_file)
    group_of = {s: f"cluster_{s.removeprefix('fold_')}" for s in splits}
    cols = list(dict.fromkeys(["genus", "family", *splits, *group_of.values()]))
    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    data = labels.drop(columns=["genus", "family"]).merge(
        split_tab[["bacdive_id", *cols]], on="bacdive_id")
    data = data[data.accession.isin(genome_of)]
    targets = sorted(data.analyte_norm.unique())
    pooled = pd.read_parquet("data/dataset_antibiotic_pooled.parquet")
    pooled = pooled[pooled.accession.isin(genome_of)]
    chk = data.merge(pooled, on=["bacdive_id", "analyte_norm"], suffixes=("", "_p"))
    assert len(chk) == len(data) and (chk.label == chk.label_p).all()
    n_lab = pooled.analyte_norm.value_counts()
    extra = sorted(set(n_lab[n_lab >= MIN_LABELS].index) - set(targets))
    pooled = pooled[pooled.analyte_norm.isin(extra)].drop(columns=["genus", "family"])
    pooled = pooled.merge(split_tab[["bacdive_id", *cols]], on="bacdive_id")
    data = pd.concat([data, pooled[data.columns]], ignore_index=True)
    drugs = sorted(data.analyte_norm.unique())
    strains = (data.drop_duplicates("bacdive_id").set_index("bacdive_id")
               [["accession", *cols]].sort_index())
    Y = (data.pivot(index="bacdive_id", columns="analyte_norm", values="label")
         .reindex(index=strains.index, columns=drugs).astype(float).to_numpy(np.float32))

    gm = pd.read_parquet("data/esm/genome_map.parquet")
    genomes = strains.accession.map(genome_of).to_numpy()
    gm = gm[gm.genome.isin(set(genomes))]
    order = {g: i for i, g in enumerate(genomes)}
    gm = gm.assign(r=gm.genome.map(order)).sort_values(["r", "uidx"], kind="stable")
    cnt = gm.groupby("r").size().reindex(range(len(genomes))).to_numpy()
    assert (cnt > 0).all()
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])

    info = json.loads((Path("data/esm") / MODEL / "RUN_INFO.json").read_text())
    emb = np.memmap(Path("data/esm") / MODEL / f"emb_pca{D_IN}.f16", np.float16, "r",
                    shape=(info["n_unique"], D_IN))
    t0 = time.time()
    E = torch.from_numpy(np.array(emb)).to(DEV)
    print(f"loaded {E.shape[0]:,} protein fingerprints x {D_IN} to the GPU "
          f"({time.time() - t0:.0f} s, {E.numel() * 2 / 1e9:.1f} GB)", flush=True)
    bags = Bags(E, torch.as_tensor(gm.uidx.to_numpy(), device=DEV),
                torch.as_tensor(off, device=DEV), torch.as_tensor(cnt, device=DEV))
    return strains, drugs, targets, torch.from_numpy(Y).to(DEV), bags, gm, group_of


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--splits-file", default="results/splits_gtdb.csv")
    ap.add_argument("--max-folds", type=int, default=None, help="timing tests only")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    strains, drugs, targets, Y, bags, gm, group_of = load(args.splits_file, args.splits)
    Ynp = Y.cpu().numpy()
    print(f"{len(strains):,} strains | {len(drugs)} drugs ({len(targets)} scored) | "
          f"{int((~np.isnan(Ynp)).sum()):,} labels | proteins per genome median "
          f"{int(bags.cnt.median())}, max {int(bags.cnt.max())}", flush=True)
    t0 = time.time()

    if args.final:
        split = "fold_d015"
        grp = strains[group_of[split]].astype(str).to_numpy()
        allx = np.arange(len(strains))
        score = [drugs.index(d) for d in targets]
        att_sum = None
        for s in range(args.seeds):
            model = fit(bags, Y, allx, grp, s)
            _, att = predict(model, bags, allx, attn=True)
            # batches run in strain order and keep protein order, so the valid
            # positions, concatenated, line up with gm's rows
            a = torch.cat([a_[:, :, score][mask] for a_, mask, _ in att])  # proteins x 8
            att_sum = a if att_sum is None else att_sum + a
            print(f"  final seed {s} done ({time.time() - t0:.0f} s, best epoch "
                  f"{BEST_EPOCHS[-1]})", flush=True)
            torch.save(model.state_dict(), f"data/models/attn_esm_seed{s}.pt")
        att_mean = (att_sum / args.seeds).cpu().numpy()            # in gm order
        rows = []
        cnt = bags.cnt.cpu().numpy()
        off = bags.off.cpu().numpy()
        pid = gm.protein_id.to_numpy()
        for i, bid in enumerate(strains.index):
            sl = slice(off[i], off[i] + cnt[i])
            for j, drug in enumerate(targets):
                if np.isnan(Ynp[i, drugs.index(drug)]):
                    continue
                w = att_mean[sl, j]
                top = np.argsort(-w)[:20]
                rows.append(pd.DataFrame({
                    "bacdive_id": bid, "drug": drug, "label": int(Ynp[i, drugs.index(drug)]),
                    "rank": np.arange(1, len(top) + 1), "protein_id": pid[sl][top],
                    "weight": w[top], "n_proteins": cnt[i]}))
        pd.concat(rows).to_parquet("data/attn_top.parquet", index=False)
        print(f"wrote data/attn_top.parquet and data/models/attn_esm_seed*.pt "
              f"({time.time() - t0:.0f} s) | {TH.summary()}")
        return

    results, oof = [], []
    for split in args.splits:
        grp = strains[group_of[split]].astype(str).to_numpy()
        fold = strains[split].to_numpy()
        prob = np.full(Ynp.shape, np.nan, np.float32)
        for k in sorted(np.unique(fold))[:args.max_folds]:
            te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            ps = []
            for s in range(args.seeds):
                t1 = time.time()
                model = fit(bags, Y, tr, grp, s)
                ps.append(predict(model, bags, te).cpu().numpy())
                print(f"    {split} fold {k} seed {s}: best epoch {BEST_EPOCHS[-1]} "
                      f"({time.time() - t1:.0f} s)", flush=True)
            prob[te] = np.mean(ps, axis=0)
            print(f"  {split} fold {k} done ({time.time() - t0:.0f} s) | {TH.summary()}",
                  flush=True)
        for drug in targets:
            j = drugs.index(drug)
            lab = ~np.isnan(Ynp[:, j]) & ~np.isnan(prob[:, j])
            y, p = Ynp[lab, j].astype(int), (prob[lab, j] > 0.5).astype(int)
            oof.append(pd.DataFrame({"bacdive_id": strains.index[lab], "drug": drug,
                                     "split": split.removeprefix("fold_"), "label": y,
                                     "prob": prob[lab, j]}))
            results.append({"drug": drug, "split": split.removeprefix("fold_"),
                            "model": "attn", "n": len(y), "mcc": mcc(y, p)})
    tag = f"attn_esm_amr_all{MIN_LABELS}_gtdb{args.tag}"
    res = pd.DataFrame(results)
    res.to_csv(f"results/baseline_{tag}.csv", index=False, float_format="%.3f",
               lineterminator="\n")
    pd.concat(oof).to_parquet(f"data/oof_{tag}.parquet", index=False)
    print("\nmean MCC over the 8 drugs (pooled out-of-fold):")
    print(res.groupby("split").mcc.mean().round(3).to_string())
    print(f"best epoch over {len(BEST_EPOCHS)} networks: median {np.median(BEST_EPOCHS):.0f}, "
          f"range {min(BEST_EPOCHS)}-{max(BEST_EPOCHS)}")
    print(f"wrote results/baseline_{tag}.csv and data/oof_{tag}.parquet "
          f"({time.time() - t0:.0f} s) | {TH.summary()}")


if __name__ == "__main__":
    main()
