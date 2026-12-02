"""Resistance point mutations: the mechanism our features cannot see.

    python src/29_point_mutations.py            (g2p env; ~10 min)

Steps 9, 11 and 12 all end the same way: the models read gene *presence*
and so learn what kind of bacterium a genome is. A large part of real
intrinsic resistance is not a gene being present or absent at all - it is
one amino acid changed in a gene every organism already has. Pfam
presence/absence and ESM-2 cluster counts are both blind to that by
construction.

Targets, chosen because they act on drugs we actually score:

    gene   Pfam      drug                 known resistance positions
    rpsL   PF00164   streptomycin         K43, K88 (uS12)
    rpsJ   PF00338   tetracycline         V57 (uS10)
    rplD   PF00573   erythromycin         63-74 loop (uL4)
    rplV   PF00237   erythromycin         82-90 loop (uL22)
    folA   PF00186   O/129 (a DHFR inhibitor, like trimethoprim)
    rsmG   PF02527   streptomycin         loss of function (gidB)

Method. For every genome, take the best-scoring protein in the family
(data/pfam_hits), then align all of them, together with the E. coli K-12
reference, to that family's Pfam HMM with hmmalign. The HMM's match
states are a common coordinate system across all 2,488 genomes, so the
column holding E. coli residue 43 holds the equivalent residue in every
other genome. Positions are read off those columns.

Numbering. Literature positions for ribosomal proteins are usually given
on the mature chain, after the initiator methionine is cleaved, while
UniProt numbers from Met1. The script resolves this by checking the
residue identity: for each target it tries both offsets and keeps the one
that produces the expected wild-type residue, and says which it used. A
target whose wild-type residue cannot be confirmed is reported and
skipped rather than guessed.

Writes
    data/mutation_features.parquet   genome x position, the residue found
    results/mutations.csv            per drug and position: how often the
                                     residue differs from E. coli in
                                     resistant vs susceptible strains
"""

from __future__ import annotations

import argparse
import csv
import gzip
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyhmmer

REF_DIR = Path("data/refs")
UA = "bacdive-g2p/0.1"

# gene, Pfam, UniProt (E. coli K-12), positions on the MATURE chain, wild type
TARGETS = [
    {"gene": "rpsL", "pfam": "PF00164", "uniprot": "P0A7S3",
     "pos": {43: "K", 88: "K"}, "drugs": ["streptomycin"]},
    {"gene": "rpsJ", "pfam": "PF00338", "uniprot": "P0A7R5",
     "pos": {57: "V"}, "drugs": ["tetracycline"]},
    {"gene": "rplD", "pfam": "PF00573", "uniprot": "P60723",
     "pos": {63: "K", 65: "G", 66: "G"}, "drugs": ["erythromycin"]},
    {"gene": "rplV", "pfam": "PF00237", "uniprot": "P61175",
     "pos": {82: "G", 84: "A", 88: "A"}, "drugs": ["erythromycin"]},
    {"gene": "folA", "pfam": "PF00186", "uniprot": "P0ABQ4",
     "pos": {27: "A", 30: "D", 31: "L"},
     "drugs": ["0129 (2,4-diamino-6,7-di-iso-propylpteridine phosphate)"]},
    {"gene": "rsmG", "pfam": "PF02527", "uniprot": "P0A6U5",
     "pos": {}, "drugs": ["streptomycin"]},     # presence/absence only
]


def reference(uid: str) -> str:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    p = REF_DIR / f"{uid}.fasta"
    if not p.exists():
        req = urllib.request.Request(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta",
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as fh:
            p.write_bytes(fh.read())
    return "".join(l.strip() for l in p.read_text().splitlines() if not l.startswith(">"))


def best_proteins(accs: list[str], fams: set[str]) -> dict[str, dict[str, str]]:
    """genome -> family -> the protein_id with the highest bit score"""
    out: dict[str, dict[str, str]] = {}
    for i, a in enumerate(accs, 1):
        p = Path("data/pfam_hits") / f"{a}.tsv.gz"
        if not p.exists():
            continue
        best: dict[str, tuple[float, str]] = {}
        with gzip.open(p, "rt", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                f = r["pfam"]
                if f in fams and int(r["n_domains"]) >= 1:
                    s = float(r["score"])
                    if f not in best or s > best[f][0]:
                        best[f] = (s, r["protein_id"])
        out[a] = {f: v[1] for f, v in best.items()}
        if i % 500 == 0:
            print(f"  scanned hits for {i:,}/{len(accs):,} genomes", flush=True)
    return out


def load_seqs(accs: list[str], want: dict[str, set[str]]) -> dict[str, str]:
    """protein_id -> sequence, for the ids we need"""
    seqs: dict[str, str] = {}
    for i, a in enumerate(accs, 1):
        ids = want.get(a)
        if not ids:
            continue
        p = Path("data/proteins") / f"{a}.faa.gz"
        if not p.exists():
            continue
        keep, pid, buf = None, None, []
        with gzip.open(p, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    if keep and pid:
                        seqs[pid] = "".join(buf)
                    pid = line[1:].split()[0]
                    keep, buf = pid in ids, []
                elif keep:
                    buf.append(line.strip())
        if keep and pid:
            seqs[pid] = "".join(buf)
        if i % 500 == 0:
            print(f"  read proteins for {i:,}/{len(accs):,} genomes", flush=True)
    return seqs


def align(hmm, ref_seq: str, named: list[tuple[str, str]]):
    """hmmalign the reference plus every genome's protein; return the aligned
    rows and which alignment column each reference residue sits in."""
    abc = pyhmmer.easel.Alphabet.amino()
    block = [pyhmmer.easel.TextSequence(name=b"__REF__", sequence=ref_seq).digitize(abc)]
    for name, s in named:
        block.append(pyhmmer.easel.TextSequence(name=name.encode(), sequence=s)
                     .digitize(abc))
    msa = pyhmmer.hmmalign(hmm, pyhmmer.easel.DigitalSequenceBlock(abc, block))
    rows = {(n.decode() if isinstance(n, bytes) else n): a
            for n, a in zip(msa.names, msa.alignment)}
    ref = rows["__REF__"]
    col_of, k = {}, 0
    for c, ch in enumerate(ref):
        if ch.isalpha():
            k += 1
            col_of[k] = c
    return rows, col_of, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pfam", type=Path, default=Path("data/pfam/Pfam-A.hmm"))
    args = ap.parse_args()

    m = np.load("data/pfam_matrix.npz", allow_pickle=True)
    accs = sorted(m["genome"].tolist())          # files are named by this
    genome_to_acc = dict(zip(m["genome"], m["accession"]))
    fams = {t["pfam"] for t in TARGETS}
    print(f"{len(accs):,} genomes | {len(fams)} families", flush=True)

    print("finding the best protein per family ...", flush=True)
    best = best_proteins(accs, fams)
    want: dict[str, set[str]] = defaultdict(set)
    for a, d in best.items():
        want[a].update(d.values())
    print("reading protein sequences ...", flush=True)
    seqs = load_seqs(accs, want)
    print(f"  {len(seqs):,} sequences", flush=True)

    # the HMMs we need, in one pass over Pfam-A.hmm
    hmms = {}
    with pyhmmer.plan7.HMMFile(args.pfam) as fh:
        for h in fh:
            a_ = h.accession or ""
            acc = (a_.decode() if isinstance(a_, bytes) else a_).split(".")[0]
            if acc in fams:
                hmms[acc] = h
                if len(hmms) == len(fams):
                    break
    print(f"loaded {len(hmms)}/{len(fams)} HMMs\n", flush=True)

    cols, notes, cols_used = {}, [], {}
    for t in TARGETS:
        fam, gene = t["pfam"], t["gene"]
        if fam not in hmms:
            print(f"{gene}: HMM {fam} not found - skipped")
            continue
        ref = reference(t["uniprot"])
        named = [(a, seqs[best[a][fam]]) for a in accs
                 if fam in best.get(a, {}) and best[a][fam] in seqs]
        if not named:
            print(f"{gene}: no genome has {fam} - skipped")
            continue
        rows, col_of, refrow = align(hmms[fam], ref, named)
        print(f"{gene} ({fam}): {len(named):,} genomes carry it "
              f"({len(named) / len(accs):.0%})")
        # one offset for the whole protein: literature numbering is either
        # on the mature chain or from Met1, and it cannot differ per residue
        scores = {}
        for off in (0, 1):
            scores[off] = sum(1 for pos, wt in t["pos"].items()
                              if pos + off <= len(ref) and ref[pos + off - 1] == wt)
        off = max(scores, key=lambda o: (scores[o], -o))
        label = ("mature chain (Met removed)" if off == 1
                 else "UniProt numbering (Met1 = 1)")
        if t["pos"] and scores[off] == 0:
            print(f"   no position verified for {gene}; positions skipped")
        elif t["pos"]:
            print(f"   numbering: {label} ({scores[off]}/{len(t['pos'])} "
                  f"wild-type residues confirmed)")
        for pos, wt in t["pos"].items():
            u = pos + off
            if u > len(ref) or ref[u - 1] != wt:
                got = ref[u - 1] if u <= len(ref) else "?"
                print(f"   {gene} {wt}{pos}: reference has {got} there, not {wt}"
                      f" - SKIPPED (the position I used was wrong)")
                continue
            c = col_of.get(u)
            if c is None or not refrow[c].isupper():
                print(f"   {gene} {wt}{pos}: not in a match column of the HMM, "
                      f"so not comparable across genomes - skipped")
                continue
            key = f"{gene}_{wt}{pos}"
            if c in [v for v in cols_used.get(gene, {}).values()]:
                print(f"   {gene} {wt}{pos}: same column as another position "
                      f"- skipped as a duplicate")
                continue
            cols_used.setdefault(gene, {})[key] = c
            cols[key] = {a: rows[a][c].upper() for a in rows if a != "__REF__"}
            n_var = len({v for v in cols[key].values() if v.isalpha()})
            wt_frac = np.mean([v == wt for v in cols[key].values()])
            print(f"   {gene} {wt}{pos}: column {c}, {n_var} residues seen, "
                  f"{wt_frac:.0%} of genomes carry the E. coli residue")
            notes.append({"feature": key, "gene": gene, "pfam": fam,
                          "wild_type": wt, "position": pos, "numbering": label,
                          "wt_fraction": round(float(wt_frac), 3),
                          "drugs": ";".join(t["drugs"])})
        # presence/absence of the gene itself (rsmG loss gives streptomycin R)
        cols[f"{gene}_present"] = {a: ("1" if fam in best.get(a, {}) else "0")
                                   for a in accs}

    df = pd.DataFrame(cols)
    df.index.name = "genome"
    df = df.reindex(accs)
    df.insert(0, "accession", [genome_to_acc.get(a, "") for a in df.index])
    df.to_parquet("data/mutation_features.parquet")
    pd.DataFrame(notes).to_csv("results/mutation_positions.csv", index=False,
                               lineterminator="\n")
    print(f"\nwrote data/mutation_features.parquet "
          f"({df.shape[0]:,} genomes x {df.shape[1] - 1} features) and "
          f"results/mutation_positions.csv")


if __name__ == "__main__":
    main()
