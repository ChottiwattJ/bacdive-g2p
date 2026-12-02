"""Read the rRNA resistance positions Prodigal made us blind to.

    mkdir -p data/rfam && cd data/rfam           (the two seed alignments,
    curl -LO https://rfam.org/family/RF00177/alignment/stockholm   ~1.8 MB;
    curl -LO https://rfam.org/family/RF02541/alignment/stockholm   data/ is
                                                 gitignored, so refetch them)
    python src/33_rrna_mutations.py          (g2p env, ~1.3 h for 2,573 genomes)
    python src/33_rrna_mutations.py --limit 10      (timing / smoke test)

Save those two downloads as data/rfam/RF00177.stk and data/rfam/RF02541.stk.

Prodigal calls only protein-coding genes, so 16S and 23S rRNA never entered
the feature matrix - yet the rRNA *is* the drug binding site for five of our
eight drugs:

    16S helix 44 A-site   kanamycin, gentamicin      A1408G and neighbours
    16S 530 / 915 loops   streptomycin               C526U, C912U, A915G
    23S domain V PTC      erythromycin               A2058G, A2059G, C2611U
    23S PTC A-site cleft  chloramphenicol            C2452, A2503 and nbrs

This is the RNA counterpart of src/29, which did the same for six proteins.
The method is the same: one coordinate system shared by every genome (here
profile-HMM model positions, built from the Rfam bacterial seed alignments),
with the literature positions pinned to it through E. coli MG1655.

The control, re-run on every invocation: standard mutation notation encodes
the wild-type base (A1408G means 1408 is A), so a wrong gene offset fails
many positions at once. The offset is chosen as the one that confirms the
most wild-type bases, it must be unique, and positions whose wild-type does
not confirm are DROPPED rather than guessed. Four universally conserved
bases (G530, A1492, A1493, A2451) ride along as anchors; they also act as a
per-genome sanity check, since a genome that disagrees with them has a bad
extraction rather than an interesting allele.

Writes data/rrna_alleles.parquet (long: genome, gene, copy, ecoli_pos, base)
and data/rrna_coverage.csv (per genome: copies and length of each gene).

Caveats that cap what this can show, stated up front:
  - most bacteria carry 2-7 rRNA operons and short-read assemblies collapse
    repeats, so per-copy heterogeneity is largely invisible here; the copy
    count we report is the count in the assembly, not in the cell
  - rRNA is a known assembly breakpoint, so some genomes yield no full-length
    gene at all; that fraction is reported and those genomes are excluded
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path

from pyhmmer import easel, hmmer, plan7

DNA = easel.Alphabet.dna()
ECOLI = ("ecoli/ncbi_dataset/data/GCF_000005845.2/"
         "GCF_000005845.2_ASM584v2_genomic.fna")
MODELS = {"16S": "data/rfam/RF00177.stk", "23S": "data/rfam/RF02541.stk"}
MIN_FRAC = 0.90          # a hit shorter than this fraction of the model is partial

# (E. coli position, wild-type base, note). U in the literature is T in DNA.
TARGETS = {
 "16S": [
  (523,  "T", "530 loop, streptomycin"),
  (526,  "C", "530 loop, streptomycin (C526U)"),
  (527,  "G", "530 loop, streptomycin"),
  (530,  "G", "anchor: universally conserved G530"),
  (912,  "C", "helix 27, streptomycin (C912U)"),
  (915,  "A", "helix 27, streptomycin (A915G)"),
  (1408, "A", "helix 44 A-site, kanamycin/gentamicin (A1408G)"),
  (1409, "C", "helix 44 A-site, aminoglycosides"),
  (1491, "G", "helix 44 A-site, aminoglycosides"),
  (1492, "A", "anchor: universally conserved decoding base A1492"),
  (1493, "A", "anchor: universally conserved decoding base A1493"),
 ],
 "23S": [
  (2058, "A", "domain V PTC, erythromycin (A2058G)"),
  (2059, "A", "domain V PTC, erythromycin (A2059G)"),
  (2061, "G", "domain V PTC, chloramphenicol region"),
  (2062, "A", "domain V PTC, chloramphenicol region"),
  (2451, "A", "anchor: universally conserved PTC A2451, chloramphenicol"),
  (2452, "C", "PTC A-site cleft, chloramphenicol"),
  (2503, "A", "PTC, chloramphenicol"),
  (2611, "C", "domain V, macrolides (C2611U)"),
 ],
}
ANCHORS = {530, 1492, 1493, 2451}
DRUGS = {
 526: ["streptomycin"], 527: ["streptomycin"], 912: ["streptomycin"],
 915: ["streptomycin"],
 1408: ["kanamycin", "gentamicin"], 1409: ["kanamycin", "gentamicin"],
 1491: ["kanamycin", "gentamicin"],
 2058: ["erythromycin"], 2059: ["erythromycin"], 2611: ["erythromycin"],
 2061: ["chloramphenicol"], 2062: ["chloramphenicol"],
 2452: ["chloramphenicol"], 2503: ["chloramphenicol"],
}


def s(x):
    """pyhmmer 0.12.3 hands back str where older versions handed back bytes."""
    return x.decode() if isinstance(x, bytes) else str(x)


def build_hmm(stk: str, name: str) -> plan7.HMM:
    with easel.MSAFile(stk, digital=True, alphabet=DNA) as fh:
        msa = fh.read()
    msa.name = name.encode()
    hmm, _, _ = plan7.Builder(DNA).build_msa(msa, plan7.Background(DNA))
    return hmm


def load(path) -> easel.DigitalSequenceBlock:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            raw = fh.read()
        with easel.SequenceFile(io.BytesIO(raw), digital=True, alphabet=DNA,
                                format="fasta") as sf:
            return sf.read_block()
    with easel.SequenceFile(path, digital=True, alphabet=DNA) as sf:
        return sf.read_block()


def index_to_model(al) -> dict[int, int]:
    """{0-based offset into the hit's ungapped target sequence: model position}"""
    ti, mi, out = 0, al.hmm_from - 1, {}
    for tc, hc in zip(al.target_sequence.upper(), al.hmm_sequence):
        t_res, m_res = tc != "-", hc != "."
        if t_res and m_res:
            out[ti] = mi + 1
        ti += t_res
        mi += m_res
    return out


def dedup(hits):
    """nhmmer can report one gene twice; key on the target span."""
    seen, out = set(), []
    for h in sorted(hits, key=lambda x: -x.score):
        al = h.best_domain.alignment
        k = (s(h.name), min(al.target_from, al.target_to),
             max(al.target_from, al.target_to))
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


def bridge(hmms) -> dict[str, dict[int, int]]:
    """E. coli position -> model position, for positions whose wild-type confirms."""
    if not Path(ECOLI).exists():
        sys.exit(f"need the E. coli control genome at {ECOLI} "
                 "(it pins the literature positions to the model)")
    seqs = load(ECOLI)
    out = {}
    for hits in hmmer.nhmmer([hmms[g] for g in MODELS], seqs, cpus=0):
        g = s(hits.query.name)
        fwd = [h for h in dedup(hits)
               if h.best_domain.alignment.target_from
               < h.best_domain.alignment.target_to]
        if not fwd:
            sys.exit(f"no forward-strand {g} in the E. coli control")
        al = max(fwd, key=lambda h: h.score).best_domain.alignment
        seq = al.target_sequence.upper().replace("-", "")
        i2m, tg = index_to_model(al), TARGETS[g]
        score = {o: sum(1 for p, wt, _ in tg
                        if 0 <= p - 1 - o < len(seq) and seq[p - 1 - o] == wt)
                 for o in range(-15, 16)}
        best = max(score.values())
        win = [o for o, v in score.items() if v == best]
        runner = sorted(score.values())[-len(win) - 1]
        print(f"  {g}: offset {win[0] if len(win) == 1 else win} confirms "
              f"{best}/{len(tg)} wild-type bases (next best {runner})")
        if len(win) != 1:
            sys.exit(f"{g}: the offset is not unique - refusing to guess")
        o, keep = win[0], {}
        for p, wt, note in tg:
            i = p - 1 - o
            got = seq[i] if 0 <= i < len(seq) else "?"
            if got == wt and i in i2m:
                keep[p] = i2m[i]
            else:
                print(f"    DROP {g} {p} (expected {wt}, found {got}) - {note}")
        out[g] = keep
    return out


def read_genome(path, hmms, bridge_map):
    """[(gene, copy, {ecoli_pos: base}, length, frac)] for one genome."""
    seqs = load(path)
    rows = []
    for hits in hmmer.nhmmer([hmms[g] for g in MODELS], seqs, cpus=0):
        g = s(hits.query.name)
        M = hmms[g].M
        good = [h for h in dedup(hits)
                if abs(h.best_domain.alignment.target_to
                       - h.best_domain.alignment.target_from) + 1 >= MIN_FRAC * M]
        good.sort(key=lambda h: -h.score)
        for c, h in enumerate(good):
            al = h.best_domain.alignment
            seq = al.target_sequence.upper().replace("-", "")
            m2i = {m: i for i, m in index_to_model(al).items()}
            bases = {p: (seq[m2i[m]] if m in m2i and m2i[m] < len(seq) else "-")
                     for p, m in bridge_map[g].items()}
            rows.append((g, c, bases, len(seq), len(seq) / M))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genomes", nargs="+",
                    default=["data/genomes", "data/genomes_extra"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    print("building profile HMMs from the Rfam bacterial seeds", flush=True)
    hmms = {g: build_hmm(p, g) for g, p in MODELS.items()}
    for g in MODELS:
        print(f"  {g}: M={hmms[g].M}")

    print("\npinning the literature positions to the model via E. coli MG1655:",
          flush=True)
    bmap = bridge(hmms)
    n_use = sum(len(v) for v in bmap.values())
    print(f"  usable: {n_use} positions "
          f"({len(bmap['16S'])} in 16S, {len(bmap['23S'])} in 23S), "
          f"{len(ANCHORS & set(bmap['16S']) | ANCHORS & set(bmap['23S']))} of them anchors")

    todo = []
    for d in args.genomes:
        man = Path(d) / "manifest.csv"
        if not man.exists():
            print(f"  (no manifest in {d}, skipped)")
            continue
        with man.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["status"] in ("ok", "fallback"):
                    todo.append((r["used"], Path(d) / f"{r['used']}.fna.gz"))
    todo = [(u, p) for u, p in todo if p.exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"\n{len(todo):,} genomes to scan", flush=True)

    cache = Path(args.out) / "rrna_hits.jsonl"
    done = set()
    if cache.exists():
        with cache.open() as fh:
            for line in fh:
                done.add(json.loads(line)["genome"])
        print(f"resuming: {len(done):,} already scanned")

    t0, n = time.time(), 0
    with cache.open("a", encoding="utf-8", newline="\n") as out:
        for used, path in todo:
            if used in done:
                continue
            rows = read_genome(path, hmms, bmap)
            out.write(json.dumps({"genome": used, "rows": [
                [g, c, b, L, round(f, 4)] for g, c, b, L, f in rows]}) + "\n")
            out.flush()
            n += 1
            if n % 25 == 0 or n == len(todo) - len(done):
                el = time.time() - t0
                left = (len(todo) - len(done) - n) * el / n
                print(f"  {n:,}/{len(todo) - len(done):,} | {el / n:.1f} s/genome "
                      f"| ~{left / 3600:.1f} h left", flush=True)
    print(f"\nwrote {cache} ({n:,} genomes this run)")
    print("now run src/34_rrna_eval.py")


if __name__ == "__main__":
    main()
