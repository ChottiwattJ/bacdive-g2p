"""Shrink every ESM-2 protein fingerprint from 1,280 to 256 numbers (PCA).

    python src/24_esm_pca.py          (esm environment; GPU; ~15 min, mostly disk)

For the attention model (25), which reads every protein of a genome: the
full fingerprints (24 GB) do not fit on the GPU; 256 PCA scores (4.8 GB)
do. Like the k-means in 14, PCA never sees a label (it is fitted on
proteins only), so nothing about resistance can leak from test genomes.

- fit: mean and covariance from 1,000,000 proteins, taken as 200 evenly
  spaced blocks of 5,000 rows (rows are ordered by genome, so the sample
  covers genomes across the whole file); eigenvectors in float64
- project: (x - mean) @ top-256 eigenvectors, divided by one global scale
  so the average square per number is 1 (keeps the geometry), float16
- GPU throttled as for every overnight job (gpu_throttle.py)

Writes data/esm/<model>/emb_pca256.f16 (memmap, n_unique x 256) and
data/esm/<model>/pca256.npz (mean, components, eigenvalues, scale,
explained variance).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from gpu_throttle import Throttle  # noqa: E402

MODEL = "esm2_t33_650M_UR50D"
K, N_BLOCKS, BLOCK, CHUNK = 256, 200, 5000, 200_000


def main():
    d = Path("data/esm") / MODEL
    info = json.loads((d / "RUN_INFO.json").read_text())
    n, dim = info["n_unique"], info["dim"]
    emb = np.memmap(d / "emb.f16", np.float16, "r", shape=(n, dim))
    th = Throttle(duty=0.5)
    t0 = time.time()

    starts = np.linspace(0, n - BLOCK, N_BLOCKS).astype(np.int64)
    s1 = torch.zeros(dim, dtype=torch.float64, device="cuda")
    s2 = torch.zeros(dim, dim, dtype=torch.float64, device="cuda")
    m = 0
    for a in starts:
        x = torch.from_numpy(np.array(emb[a:a + BLOCK])).cuda().double()
        with th:
            s1 += x.sum(0)
            s2 += x.T @ x
        m += len(x)
    mean = s1 / m
    cov = s2 / m - torch.outer(mean, mean)
    evals, evecs = torch.linalg.eigh(cov)                 # ascending
    evals, evecs = evals.flip(0), evecs.flip(1)
    comp = evecs[:, :K]
    explained = float(evals[:K].sum() / evals.sum())
    scale = float(torch.sqrt(evals[:K].sum() / K))
    print(f"fit on {m:,} proteins ({time.time() - t0:.0f} s): top {K} components keep "
          f"{explained:.1%} of the variance (top 10: {float(evals[:10].sum() / evals.sum()):.1%})",
          flush=True)

    out = np.memmap(d / f"emb_pca{K}.f16", np.float16, "w+", shape=(n, K))
    mean32, comp32 = mean.float(), comp.float()
    for i, a in enumerate(range(0, n, CHUNK)):
        x = torch.from_numpy(np.array(emb[a:a + CHUNK])).cuda().float()
        with th:
            y = ((x - mean32) @ comp32 / scale).half()
        out[a:a + len(x)] = y.cpu().numpy()
        if i % 10 == 0:
            print(f"  projected {min(a + CHUNK, n):,} / {n:,} ({time.time() - t0:.0f} s)",
                  flush=True)
    out.flush()

    # check: reconstruct a few rows, compare with the original
    idx = np.random.default_rng(0).choice(n, 2000, replace=False)
    idx.sort()
    x = torch.from_numpy(np.array(emb[idx])).cuda().float()
    y = torch.from_numpy(np.array(out[idx])).cuda().float() * scale
    rec = y @ comp32.T + mean32
    cos = torch.nn.functional.cosine_similarity(rec, x).mean().item()
    np.savez(d / f"pca{K}.npz", mean=mean.cpu().numpy(), components=comp.cpu().numpy(),
             eigenvalues=evals.cpu().numpy(), scale=scale, explained=explained)
    print(f"check: reconstructed vs original fingerprint, mean cosine {cos:.4f}")
    print(f"wrote {d}/emb_pca{K}.f16 and pca{K}.npz ({time.time() - t0:.0f} s) | {th.summary()}")


if __name__ == "__main__":
    main()
