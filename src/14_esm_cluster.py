"""Group ESM-2 protein embeddings into clusters; count clusters per genome.

Run in the esm environment (needs the GPU):

    python src/14_esm_cluster.py                                  # the real run
    python src/14_esm_cluster.py --k 500 --train 200000 --iters 5 --out data/esm_test

Each cluster plays the role a Pfam family plays in 07/09, except that the
groups are learned from the embeddings instead of curated: proteins whose
ESM-2 embeddings point the same way end up together, Pfam domain or not.

Method (settings fixed before looking at any model results):
- embeddings centred on their overall mean, then scaled to length 1, so
  clustering is by cosine similarity (spherical k-means)
- k-means fitted on a random TRAIN of the unique proteins (seed 0; all
  9.36M do not fit in GPU memory at once), ITERS rounds, starting from
  k random proteins; an empty cluster is restarted on the worst-fitting
  protein
- every unique protein is then put in its nearest cluster
- k = 5,000, 20,000 and 50,000; 20,000 is the main one (close to the
  28k Pfam families in these genomes), the others show whether the
  number matters

The clustering never sees labels or folds. It does see the proteins of
test-fold genomes, so it is like building a protein-family database
from every genome we have; no label information can leak through it.

Input: data/esm/<model>/emb.f16 and done.npy (13), data/esm/genome_map.parquet,
data/genomes/manifest.csv.

Output:
- data/esm/<model>/clusters_k<k>.npz   cluster (int32 per unique protein,
      by uidx), cosine to its centroid (float16), centroids (float16),
      mean (the centring vector)
- data/esm_k<k>_matrix.npz   genomes x clusters, same layout as
      data/pfam_matrix.npz: X uint8 = number of the genome's proteins in
      the cluster (capped at 255); bacdive_id, accession, genome row
      labels; cluster column labels
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from runtime import keep_awake  # noqa: E402

MODEL = "esm2_t33_650M_UR50D"
KS = [5000, 20000, 50000]
TRAIN = 4_000_000
ITERS = 30
READ_ROWS = 200_000       # rows read from disk at a time
SIM_ROWS = 32_768         # rows compared with all centroids at a time


def prep(raw: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """fp16 raw embeddings -> centred, unit-length fp16."""
    return torch.nn.functional.normalize(raw.float() - mean, dim=1).half()


def assign(X: torch.Tensor, C: torch.Tensor):
    """Nearest centroid (highest cosine) for each row of X."""
    lab = torch.empty(len(X), dtype=torch.int64, device=X.device)
    sim = torch.empty(len(X), dtype=torch.float32, device=X.device)
    for a in range(0, len(X), SIM_ROWS):
        v, i = (X[a:a + SIM_ROWS] @ C.T).max(1)
        lab[a:a + SIM_ROWS], sim[a:a + SIM_ROWS] = i, v.float()
    return lab, sim


def kmeans(X: torch.Tensor, k: int, iters: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].float()
    prev = None
    for it in range(1, iters + 1):
        t = time.time()
        lab, sim = assign(X, C.half())
        sums = torch.zeros_like(C)
        for a in range(0, len(X), SIM_ROWS):
            sums.index_add_(0, lab[a:a + SIM_ROWS], X[a:a + SIM_ROWS].float())
        counts = torch.bincount(lab, minlength=k)
        empty = torch.nonzero(counts == 0).flatten()
        if len(empty):
            worst = sim.argsort()[:len(empty)]
            sums[empty] = X[worst].float()
        C = torch.nn.functional.normalize(sums, dim=1)
        moved = "" if prev is None else f" | {(lab != prev).float().mean():.2%} changed cluster"
        print(f"    k={k:,} round {it:>2}/{iters}: mean cosine to centroid "
              f"{sim.mean():.4f} | {len(empty)} empty{moved} | {time.time() - t:.1f} s",
              flush=True)
        prev = lab
    return C.half()


def genome_rows(manifest: Path, genomes_in_map: set[str]):
    with manifest.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["status"] in ("ok", "fallback") and r["used"] in genomes_in_map]
    rows.sort(key=lambda r: r["requested"])            # same order as 07
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--k", type=int, nargs="+", default=KS)
    ap.add_argument("--train", type=int, default=TRAIN)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--out", type=Path, default=Path("data"),
                    help="where the matrices go (cluster files go next to emb.f16 "
                         "unless this is not data/)")
    args = ap.parse_args()
    keep_awake()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    d = Path("data/esm") / args.model
    info = json.loads((d / "RUN_INFO.json").read_text())
    n, dim = info["n_unique"], info["dim"]
    done = np.load(d / "done.npy")
    if not done.all():
        sys.exit(f"embedding not finished: {done.sum():,}/{n:,}")
    emb = np.memmap(d / "emb.f16", np.float16, "r", shape=(n, dim))
    cdir = d if args.out == Path("data") else args.out
    args.out.mkdir(parents=True, exist_ok=True)

    # pass 1: overall mean + random training sample, kept on the GPU
    t0 = time.time()
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(n, min(args.train, n), replace=False))
    X = torch.empty(len(pick), dim, dtype=torch.float16, device="cuda")
    total = torch.zeros(dim, dtype=torch.float64, device="cuda")
    filled = 0
    for a in range(0, n, READ_ROWS):
        raw = torch.from_numpy(np.array(emb[a:a + READ_ROWS])).cuda()
        total += raw.double().sum(0)
        p = pick[(pick >= a) & (pick < a + READ_ROWS)] - a
        X[filled:filled + len(p)] = raw[torch.from_numpy(p).cuda()]
        filled += len(p)
    mean = (total / n).float()
    for a in range(0, len(X), READ_ROWS):
        X[a:a + READ_ROWS] = prep(X[a:a + READ_ROWS], mean)
    print(f"{n:,} proteins | mean computed, {len(X):,} sampled for training "
          f"({time.time() - t0:.0f} s)", flush=True)

    cents = {}
    for k in args.k:
        t = time.time()
        print(f"  fitting k={k:,} on {len(X):,} proteins, {args.iters} rounds", flush=True)
        cents[k] = kmeans(X, k, args.iters)
        print(f"  k={k:,} fitted in {time.time() - t:.0f} s", flush=True)
    del X
    torch.cuda.empty_cache()

    # pass 2: put every unique protein in its nearest cluster, for every k
    t = time.time()
    lab = {k: np.empty(n, np.int32) for k in args.k}
    sim = {k: np.empty(n, np.float16) for k in args.k}
    for a in range(0, n, READ_ROWS):
        x = prep(torch.from_numpy(np.array(emb[a:a + READ_ROWS])).cuda(), mean)
        for k in args.k:
            l, s = assign(x, cents[k])
            lab[k][a:a + len(x)] = l.cpu().numpy()
            sim[k][a:a + len(x)] = s.cpu().numpy()
    print(f"all {n:,} proteins assigned ({time.time() - t:.0f} s)", flush=True)

    # genome x cluster counts
    gm = pd.read_parquet("data/esm/genome_map.parquet")
    rows = genome_rows(Path("data/genomes/manifest.csv"), set(gm.genome.unique()))
    row_of = {r["used"]: i for i, r in enumerate(rows)}
    gm = gm[gm.genome.isin(row_of)]
    gcode = gm.genome.map(row_of).to_numpy(np.int64)
    uidx = gm.uidx.to_numpy()
    G = len(rows)
    for k in args.k:
        np.savez(cdir / f"clusters_k{k}.npz", cluster=lab[k], cosine=sim[k],
                 centroids=cents[k].cpu().numpy(), mean=mean.cpu().numpy())
        c = lab[k][uidx].astype(np.int64)
        X = np.bincount(gcode * k + c, minlength=G * k).reshape(G, k)
        X = np.minimum(X, 255).astype(np.uint8)
        np.savez_compressed(
            args.out / f"esm_k{k}_matrix.npz", X=X, cluster=np.arange(k),
            bacdive_id=np.array([int(r["bacdive_id"]) for r in rows]),
            accession=np.array([r["requested"] for r in rows]),
            genome=np.array([r["used"] for r in rows]))
        size = np.bincount(lab[k], minlength=k)
        present = X > 0
        per_cl = present.sum(0)
        print(f"\nk={k:,}: unique proteins per cluster median {np.median(size):,.0f} "
              f"(min {size.min():,}, max {size.max():,}) | cosine to centroid "
              f"median {np.median(sim[k].astype(np.float32)):.3f}\n"
              f"  matrix {G:,} genomes x {k:,} | clusters per genome median "
              f"{np.median(present.sum(1)):,.0f} | in >= 1% of genomes "
              f"{(per_cl >= 0.01 * G).sum():,} | in every genome {(per_cl == G).sum():,}",
              flush=True)
    print(f"\nwrote {cdir}/clusters_k*.npz and {args.out}/esm_k*_matrix.npz "
          f"({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
