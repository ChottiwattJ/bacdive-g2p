"""Predict antibiotic resistance for one bacterial genome.

Run in the g2p environment (activated, or via conda run -n g2p):

    python src/predict.py path/to/genome.fna          # .fna / .fa / .fasta, or .gz
    python src/predict.py genome.fna.gz --cpus 8

Steps: Prodigal gene calling and a Pfam 39.0 scan exactly as in 06 (same
code), presence of the model's 15,252 Pfam families, then the saved
multi-task network from 17 (average of 5 seeds; trained on 63 antibiotics,
reported for the 8 that were tested). Takes ~1 min, mostly the
Pfam scan (only the model's families are searched; GA cutoffs are bit
scores, so this gives the same calls as the full scan).

Prints, per drug: the predicted probability of resistance; the lab results
of the closest genomes in the training data (most similar Pfam content);
and how well this model did in testing on families it had never seen
(MCC; 0 = coin flip, 1 = perfect). If the closest relatives all agree, the
prediction is probably just echoing them; if there are no close relatives,
expect the "unseen family" accuracy.

Not a diagnostic: trained on ~2,200 mostly environmental BacDive type
strains, 8 drugs, lab methods that vary between labs.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyhmmer

sys.path.insert(0, str(Path(__file__).parent))
gp = importlib.import_module("06_genes_pfam")

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"0129 (2,4-diamino-6,7-di-iso-propylpteridine phosphate)": "O/129"}


def read_fasta(path: Path) -> list[tuple[str, bytes]]:
    opener = gzip.open if path.suffix == ".gz" else open
    contigs, name, chunks = [], None, []
    with opener(path, "rb") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(b">"):
                if name is not None:
                    contigs.append((name, b"".join(chunks)))
                name, chunks = line[1:].split()[0].decode(), []
            elif line:
                chunks.append(line)
    if name is not None:
        contigs.append((name, b"".join(chunks)))
    if not contigs:
        sys.exit(f"no sequences found in {path}")
    return contigs


def forward(model, x: np.ndarray) -> np.ndarray:
    """Mean resistance probability over the saved seeds; x: (n, features)."""
    ps = []
    for s in range(int(model["n_seeds"])):
        h = np.maximum(x @ model[f"W1_{s}"] + model[f"b1_{s}"], 0)
        ps.append(1 / (1 + np.exp(-(h @ model[f"W2_{s}"] + model[f"b2_{s}"]))))
    return np.mean(ps, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("genome", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "data/models/amr_pfam.npz")
    ap.add_argument("--pfam", type=Path, default=ROOT / "data/pfam/Pfam-A.hmm")
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    ap.add_argument("--relatives", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()

    model = dict(np.load(args.model, allow_pickle=False))
    feats = model["features"]
    col_of = {f: j for j, f in enumerate(feats)}
    ref = np.unpackbits(model["ref_bits"], axis=1)[:, :int(model["ref_n_features"])]

    # 0. check this machine's numpy maths reproduces the trained network
    idx = np.searchsorted(model["ref_accession"], model["check_accession"])
    assert (model["ref_accession"][idx] == model["check_accession"]).all()
    err = np.abs(forward(model, ref[idx].astype(np.float32)) - model["check_prob"]).max()
    if err > 1e-4:
        sys.exit(f"model check failed (max difference {err:.2g}); not predicting")

    # 1. genes
    contigs = read_fasta(args.genome)
    size = sum(len(s) for _, s in contigs)
    proteins = gp.call_genes("query", contigs)
    print(f"{args.genome.name}: {len(contigs):,} contigs, {size / 1e6:.2f} Mb, "
          f"{len(proteins):,} proteins", flush=True)

    # 2. Pfam scan, the model's families only
    with pyhmmer.plan7.HMMFile(args.pfam) as fh:
        hmms = [h for h in fh if (h.accession.decode() if isinstance(h.accession, bytes)
                                  else h.accession).split(".")[0] in col_of]
    seqs = {}
    for pid, *_r, prot in proteins:
        seqs.setdefault(gp.seq_key(prot), prot)
    hits = gp.scan_unique(hmms, seqs, args.cpus)
    x = np.zeros(len(feats), np.float32)
    for rows in hits.values():
        for pfam, _score, n_dom, *_ in rows:
            if n_dom >= 1:                         # Pfam's convention, as in 07
                x[col_of[pfam]] = 1
    print(f"Pfam: {int(x.sum()):,} of the model's {len(feats):,} families present "
          f"({time.time() - t0:.0f} s)\n", flush=True)

    # 3. closest training genomes (Jaccard similarity of Pfam content)
    inter = ref @ x
    union = ref.sum(1) + x.sum() - inter
    sim = inter / np.maximum(union, 1)
    order = np.argsort(-sim)[:args.relatives]
    print("Closest genomes in the training data (share of Pfam families in common):")
    for i in order[:5]:
        print(f"  {sim[i]:.2f}  {model['ref_species'][i]}  "
              f"({model['ref_family'][i]})  {model['ref_accession'][i]}")
    if sim[order[0]] > 0.999:
        print("  -> this genome IS in the training data, so its prediction is not "
              "a fair test")
    elif sim[order[0]] < 0.5:
        print("  -> no close relative in the training data: expect the 'unseen "
              "family' accuracy below")

    # 4. prediction
    p = forward(model, x[None])[0][model["out_index"]]     # the 8 tested drugs
    labs = model["ref_labels"][order]
    print(f"\n{'drug':16s} {'P(resist)':>9s}  call  relatives R/S (of {args.relatives})"
          f"  tested MCC, unseen genus / family")
    for j, drug in enumerate(model["drugs"]):
        r, s = int((labs[:, j] == 1).sum()), int((labs[:, j] == 0).sum())
        call = "R" if p[j] > 0.5 else "S"
        print(f"{SHORT.get(drug, drug):16s} {p[j]:9.2f}  {call:>4s}  "
              f"{r:>3d} R / {s:<3d} S{'':13s}"
              f"{model['cv_mcc_genus'][j]:.2f} / {model['cv_mcc_family'][j]:.2f}")
    print(f"\nP > 0.5 is called resistant. Done in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
