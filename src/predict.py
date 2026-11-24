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

Prints three short tables: the genome (and whether it is in the training
data), its closest training genomes (Jaccard similarity of Pfam content;
the genome itself is left out), and per drug: probability of resistance,
call (Resistant >= 0.6, Probably Resistant 0.5-0.6, Probably Susceptible
0.4-0.5, Susceptible <= 0.4; the tested accuracy uses the 0.5 cut-off), lab results of the 10 closest
training genomes, and reliability = this model's tested MCC on families
it had never seen (high >= 0.4, medium >= 0.3, low < 0.3).

With --esm, the esm environment also embeds the proteins with ESM-2 on the
GPU (src/esm_features.py, ~30 s), and the result is the average of the Pfam
and ESM-2 cluster networks (its tested MCC is shown instead).

With --all, every antibiotic the network predicts (63) is listed, most
reliable first, with its tested MCC (16 --all-drugs 30 --score-all) and
number of training labels; "none" = no better than chance in testing.

Not a diagnostic: trained on ~2,200 mostly environmental BacDive type
strains, 8 drugs, lab methods that vary between labs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyhmmer

sys.path.insert(0, str(Path(__file__).parent))
gp = importlib.import_module("06_genes_pfam")

ROOT = Path(__file__).resolve().parent.parent
STEPS = 4                       # 5 with --esm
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


def hmm_acc(h) -> str:
    a = h.accession.decode() if isinstance(h.accession, bytes) else h.accession
    return a.split(".")[0]


def load_model_hmms(pfam: Path, col_of: dict) -> list:
    """The model's Pfam HMMs, read from Pfam-A.hmm (~30 s), with a progress
    bar from the position in the file."""
    total = pfam.stat().st_size
    hmms = []
    with open(pfam, "rb") as raw, pyhmmer.plan7.HMMFile(raw) as fh:
        for i, h in enumerate(fh):
            if hmm_acc(h) in col_of:
                hmms.append(h)
            if i % 500 == 0:
                print(f"\r[3/{STEPS}] {'Loading Pfam models':24s}{bar(raw.tell() / total)}",
                      end="", flush=True)
    print(f"\r[3/{STEPS}] {'Loading Pfam models':24s}{bar(1)}", end="", flush=True)
    return hmms


def bar(f: float, width: int = 30) -> str:
    n = int(min(f, 1) * width)
    return f"[{'#' * n}{'-' * (width - n)}] {int(min(f, 1) * 100):3d}%"


def esm_python() -> Path:
    """The esm environment's python, next to this (g2p) environment."""
    envs = Path(sys.executable).parent.parent
    if os.name != "nt":
        envs = envs.parent
    return envs / "esm" / ("python.exe" if os.name == "nt" else "bin/python")


def run_esm(python: Path, proteins, label: str) -> np.ndarray:
    """ESM-2 cluster ids present in the genome, via src/esm_features.py in
    the esm environment (activated by hand: its DLL folders first on PATH)."""
    env = dict(os.environ)
    d = python.parent
    if os.name == "nt":
        dirs = [d, d / "Library/mingw-w64/bin", d / "Library/usr/bin",
                d / "Library/bin", d / "Scripts", d / "bin"]
    else:
        dirs = [d]
    env["PATH"] = os.pathsep.join(map(str, dirs)) + os.pathsep + env.get("PATH", "")
    env["CONDA_PREFIX"] = str(d if os.name == "nt" else d.parent)
    with tempfile.TemporaryDirectory() as tmp:
        faa, out = Path(tmp) / "proteins.faa", Path(tmp) / "esm.npz"
        faa.write_text("".join(f">{pid}\n{prot}\n" for pid, *_r, prot in proteins))
        r = subprocess.run([str(python), str(Path(__file__).parent / "esm_features.py"),
                            str(faa), str(out), "--label", label], env=env, cwd=ROOT)
        if r.returncode != 0 or not out.exists():
            sys.exit(f"\nESM step failed (exit {r.returncode}); run without --esm")
        return np.load(out)["clusters"]


def fingerprint(prots) -> str:
    """Order-free hash of a genome's set of predicted protein sequences:
    equal only for the same genome (Prodigal is deterministic)."""
    h = hashlib.blake2b(digest_size=16)
    for p in sorted(set(prots)):
        h.update(p.encode() + b"\n")
    return h.hexdigest()


def ref_fingerprints(model) -> np.ndarray:
    """Fingerprint of every training genome, from data/proteins (06). Built
    once (~1-2 min, progress bar) and kept in data/models."""
    path = ROOT / "data/models/ref_fingerprints.npz"
    acc = model["ref_accession"]
    if path.exists():
        f = np.load(path)
        if (f["accession"].shape == acc.shape and (f["accession"] == acc).all()):
            return f["fingerprint"]
    out = []
    for i, a in enumerate(acc):
        faa = next((ROOT / "data/proteins").glob(f"{a}.*.faa.gz"))
        prots, cur = [], []
        with gzip.open(faa, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    if cur:
                        prots.append("".join(cur))
                    cur = []
                else:
                    cur.append(line.strip())
        if cur:
            prots.append("".join(cur))
        out.append(fingerprint(prots))
        if i % 50 == 0 or i == len(acc) - 1:
            print(f"\r[0/{STEPS}] {'Fingerprints (1st run)':24s}{bar((i + 1) / len(acc))}",
                  end="", flush=True)
    print(flush=True)
    np.savez(path, accession=acc, fingerprint=np.array(out))
    return np.array(out)


def check_model(model, path):
    """This machine's numpy maths must reproduce the trained network."""
    ref = np.unpackbits(model["ref_bits"], axis=1)[:, :int(model["ref_n_features"])]
    idx = np.searchsorted(model["ref_accession"], model["check_accession"])
    assert (model["ref_accession"][idx] == model["check_accession"]).all()
    err = np.abs(forward(model, ref[idx].astype(np.float32)) - model["check_prob"]).max()
    if err > 1e-4:
        sys.exit(f"model check failed for {path} (max difference {err:.2g})")
    return ref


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
    ap.add_argument("--esm", action="store_true",
                    help="also use ESM-2 (GPU, ~30 s more): average of the Pfam "
                         "and ESM-2 cluster networks")
    ap.add_argument("--all", action="store_true",
                    help="show all 63 antibiotics the network predicts, sorted by "
                         "tested reliability (default: the 8 main drugs)")
    ap.add_argument("--esm-model", type=Path,
                    default=ROOT / "data/models/amr_esm_k20000.npz")
    ap.add_argument("--esm-python", type=Path, default=None,
                    help="python of the esm environment (default: found next to this one)")
    args = ap.parse_args()
    t0 = time.time()
    global STEPS
    STEPS = 5 if args.esm else 4

    model = dict(np.load(args.model, allow_pickle=False))
    feats = model["features"]
    col_of = {f: j for j, f in enumerate(feats)}
    ref = check_model(model, args.model)
    if args.esm:
        esm_model = dict(np.load(args.esm_model, allow_pickle=False))
        check_model(esm_model, args.esm_model)
        assert (esm_model["drugs"] == model["drugs"]).all()

    def step(n, text):
        print(f"[{n}/{STEPS}] {text:24s}", end="", flush=True)

    def done(extra=""):
        print(f"{extra}  ({time.time() - t_step:.0f} s)", flush=True)

    # 1. genes
    t_step = time.time()
    step(1, "Reading genome")
    contigs = read_fasta(args.genome)
    size = sum(len(s) for _, s in contigs)
    done(f"{size / 1e6:.2f} Mb")
    t_step = time.time()
    step(2, "Finding genes")
    proteins = gp.call_genes("query", contigs)
    done(f"{len(proteins):,} proteins")

    # 2. Pfam scan, the model's families only
    t_step = time.time()
    step(3, "Loading Pfam models")
    hmms = load_model_hmms(args.pfam, col_of)
    done(f"  {len(hmms):,} families")
    seqs = {}
    for pid, *_r, prot in proteins:
        seqs.setdefault(gp.seq_key(prot), prot)

    t_step = time.time()
    n_done = [0]

    def progress(_hmm, total):
        n_done[0] += 1
        if n_done[0] % 150 == 0 or n_done[0] == total:
            f = n_done[0] / total
            print(f"\r[4/{STEPS}] {'Scanning Pfam':24s}{bar(f)}", end="", flush=True)

    hits = gp.scan_unique(hmms, seqs, args.cpus, callback=progress)
    done(f"  {len(seqs):,} unique proteins")
    x = np.zeros(len(feats), np.float32)
    for rows in hits.values():
        for pfam, _score, n_dom, *_ in rows:
            if n_dom >= 1:                         # Pfam's convention, as in 07
                x[col_of[pfam]] = 1

    if args.esm:
        ids = run_esm(args.esm_python or esm_python(), proteins,
                      f"[5/{STEPS}] {'Embedding (ESM-2)':24s}")
        ecol = {int(c): j for j, c in enumerate(esm_model["features"])}
        x_esm = np.zeros(len(ecol), np.float32)
        for c in ids:
            if int(c) in ecol:                     # clusters the model uses
                x_esm[ecol[int(c)]] = 1

    # 3. closest training genomes (Jaccard similarity of Pfam content).
    #    "In training data" = exactly the same proteins as a training
    #    genome (fingerprint); that genome is left out of the relatives.
    #    (Similar strains can share every Pfam family, so similarity
    #    cannot tell.)
    inter = ref @ x
    union = ref.sum(1) + x.sum() - inter
    sim = inter / np.maximum(union, 1)
    same = np.flatnonzero(ref_fingerprints(model) ==
                          fingerprint([prot for *_r, prot in proteins]))
    ranked = np.array([i for i in np.argsort(-sim) if i not in set(same)])
    order = ranked[:5]
    if len(same):
        note = f"In training data ({', '.join(model['ref_accession'][same])})"
    elif sim[ranked[0]] < 0.5:
        note = "No close relative in training data"
    else:
        note = "Not in training data"

    # 4. prediction
    p = forward(model, x[None])[0]                        # every output antibiotic
    if args.esm:
        p = (p + forward(esm_model, x_esm[None])[0]) / 2
    if args.all:
        # all outputs, most reliable first; MCC of the average with --esm
        src = esm_model if args.esm else model
        cv_family = src["all_cv_mcc_family_avg" if args.esm else "all_cv_mcc_family"]
        rows = sorted(range(len(p)), key=lambda j: -cv_family[j])
        names, n_lab = model["all_outputs"], model["all_n_labels"]
        lab_all = model["all_ref_labels"]
    else:
        # the 8 main drugs
        cv_family = (esm_model["cv_mcc_family_avg"] if args.esm
                     else model["cv_mcc_family"])
        p = p[model["out_index"]]
        rows = range(len(p))
        names, n_lab = model["drugs"], None
        lab_all = model["ref_labels"]

    esm_line = (f"\n  ESM-2       {int(x_esm.sum()):,} / {len(x_esm):,} model clusters"
                if args.esm else "")
    print(f"""
GENOME
  File        {args.genome.name}
  Size        {size / 1e6:.2f} Mb, {len(contigs):,} contig{'s' * (len(contigs) != 1)}, {len(proteins):,} proteins
  Pfam        {int(x.sum()):,} / {len(feats):,} model families{esm_line}
  Model       {"Pfam + ESM-2 (average)" if args.esm else "Pfam"}
  Status      {note}

CLOSEST TRAINING GENOMES
  {'Sim':>4s}  {'Species':32s} {'Family':22s} Accession""")
    for i in order[:5]:
        print(f"  {sim[i]:4.2f}  {model['ref_species'][i][:32]:32s} "
              f"{model['ref_family'][i][:22]:22s} {model['ref_accession'][i]}")

    w = 26 if args.all else 16
    labels_col = f"  {'Labels':>6s}" if args.all else ""
    print(f"""
PREDICTION{' (all antibiotics, most reliable first)' if args.all else ''}
  {'Drug':{w}s} {'P(R)':>5s}  {'Call':21s}  {'Relatives':9s} {'Sim':>4s}  Reliability{labels_col}""")
    for j in rows:
        drug = names[j]
        # the closest training genomes that were tested on this drug
        rel = ranked[lab_all[ranked, j] >= 0][:args.relatives]
        r, s_ = int((lab_all[rel, j] == 1).sum()), int((lab_all[rel, j] == 0).sum())
        msim = sim[rel].mean() if len(rel) else float("nan")
        call = ("Resistant" if p[j] >= 0.6 else "Probably Resistant" if p[j] > 0.5
                else "Probably Susceptible" if p[j] > 0.4 else "Susceptible")
        m = round(float(cv_family[j]), 2)     # label and shown value agree
        trust = ("high" if m >= 0.4 else "medium" if m >= 0.3 else "low" if m >= 0.1
                 else "none")
        extra = f"  {n_lab[j]:6,}" if args.all else ""
        print(f"  {SHORT.get(drug, drug)[:w]:{w}s} {p[j]:5.2f}  {call:21s}  "
              f"{f'{r}R {s_}S':9s} {msim:4.2f}  {f'{trust} ({m:.2f})':13s}{extra}".rstrip())
    labels_note = ("\n  Labels       lab results the network was trained on for that drug"
                   if args.all else "")
    print(f"""
  P(R)         probability of resistance
  Call         Resistant            P >= 0.6
               Probably Resistant   P 0.5-0.6
               Probably Susceptible P 0.4-0.5
               Susceptible          P <= 0.4
  Relatives    lab results of the {args.relatives} closest training genomes tested on that drug
  Sim          their mean similarity to this genome (share of Pfam families in common)
  Reliability  tested MCC on unseen families: high >= 0.4, medium >= 0.3, low >= 0.1,
               none < 0.1 (no better than chance){labels_note}

  Time {time.time() - t0:.0f} s""")

if __name__ == "__main__":
    main()
