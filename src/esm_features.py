"""ESM-2 cluster profile of one genome's proteins (helper for predict.py --esm).

Run in the esm environment (torch, GPU); predict.py starts it itself:

    python src/esm_features.py proteins.faa out.npz

Same steps as training: ESM-2 650M fp16 with the lean forward pass of 13
(mean of the last layer; proteins > 1,022 aa in chunks), then 14's
clustering: centre on the saved mean, scale to length 1, nearest of the
saved k = 20,000 centroids. All maths in torch (numpy matrix maths next to
torch crashes on this PC: two OpenMP runtimes).

Writes out.npz: clusters = the cluster ids present in the genome.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
emb13 = importlib.import_module("13_esm_embed")
ROOT = Path(__file__).resolve().parent.parent
MODEL = "esm2_t33_650M_UR50D"


def read_faa(path: Path) -> list[str]:
    seqs, chunks = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if chunks:
                seqs.append("".join(chunks))
            chunks = []
        elif line:
            chunks.append(line.strip())
    if chunks:
        seqs.append("".join(chunks))
    return seqs


def bar(f: float, width: int = 30) -> str:
    n = int(min(f, 1) * width)
    return f"[{'#' * n}{'-' * (width - n)}] {int(min(f, 1) * 100):3d}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("faa", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=20000)
    ap.add_argument("--label", default="Embedding (ESM-2)")
    args = ap.parse_args()
    t0 = time.time()

    seqs = sorted(set(read_faa(args.faa)))
    lengths = np.array([len(s) for s in seqs])
    model, convert, n_layers, dim, torch = emb13.load_model(MODEL, "fp16")
    order = np.argsort(lengths, kind="stable")
    E = torch.empty(len(seqs), dim, dtype=torch.float16)
    done = 0
    for b in emb13.batches(order, lengths, 12000):
        short = [u for u in b if lengths[u] <= emb13.MAX_RES]
        if short:
            E[short] = torch.from_numpy(emb13.embed_batch(
                model, convert, n_layers, torch, [seqs[u] for u in short])).half()
        for u in b:
            if lengths[u] > emb13.MAX_RES:
                E[u] = torch.from_numpy(emb13.embed_long(
                    model, convert, n_layers, torch, seqs[u])).half()
        done += len(b)
        print(f"\r{args.label:30s}{bar(done / len(seqs))}", end="", flush=True)

    c = np.load(ROOT / f"data/esm/{MODEL}/clusters_k{args.k}.npz")
    C = torch.from_numpy(c["centroids"]).cuda()
    mean = torch.from_numpy(c["mean"]).cuda()
    X = torch.nn.functional.normalize(E.cuda().float() - mean, dim=1).half()
    lab = torch.cat([(X[a:a + 4096] @ C.T).argmax(1) for a in range(0, len(X), 4096)])
    clusters = torch.unique(lab).cpu().numpy()
    np.savez(args.out, clusters=clusters, n_unique=len(seqs))
    print(f"  {len(clusters):,} clusters  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
