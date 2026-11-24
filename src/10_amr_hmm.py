"""Find known resistance-gene families with AMRFinderPlus's curated HMMs.

    python src/10_amr_hmm.py                # every genome with proteins
    python src/10_amr_hmm.py --limit 8      # test on a few

This is the HMM half of NCBI AMRFinderPlus, run with pyhmmer on Windows
(AMRFinderPlus itself needs Linux/macOS). It does NOT do AMRFinderPlus's
BLASTP step against reference proteins, so it reports gene families
(e.g. "class A beta-lactamase TEM"), not named alleles, and misses genes
that only the BLAST step would find. Point mutations are not covered.

Input
- data/proteins/<acc>.faa.gz        Prodigal proteins from 06_genes_pfam.py
- data/amrfinder_db/AMR.LIB         AMRFinderPlus HMM library (NCBIfams)
- data/amrfinder_db/fam.tsv         per-family cutoffs, type, class, subclass
  (both from ftp.ncbi.nlm.nih.gov/pathogen/Antimicrobial_resistance/
   AMRFinderPlus/database/latest/)

Rules, following the AMRFinderPlus methods page (github.com/ncbi/amr/wiki):
- a protein matches a family if full-sequence score >= hmm_tc1 AND best
  domain score >= hmm_tc2 (fam.tsv columns 5 and 6)
- each protein keeps only its highest full-score family
- families with reportable == 0 are decoys for harmless look-alikes
  (e.g. "HARLDQ_not_B3"): a protein whose best family is a decoy is
  dropped, as AMRFinderPlus does

Output, per genome (atomic, skipped on restart):
- data/amr_hits/<acc>.tsv.gz  protein_id, node_id, gene_symbol, hmm_id,
  full_score, dom_score, type, subtype, class, subclass, reportable
  (header only if nothing was found)
- data/amr_hits/RUN_INFO.json  database version, pyhmmer version, machine
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import pyhmmer

sys.path.insert(0, str(Path(__file__).parent))
from runtime import keep_awake, write_gz_atomic  # noqa: E402

AMINO = pyhmmer.easel.Alphabet.amino()
GENOMES_PER_BATCH = 64
FIELDS = ["protein_id", "node_id", "gene_symbol", "hmm_id", "full_score",
          "dom_score", "type", "subtype", "class", "subclass", "reportable"]


def read_families(path: Path) -> dict[str, dict]:
    """hmm accession (NF...) -> fam.tsv row, for families that have an HMM."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(fh, delimiter="\t")
        rows.fieldnames[0] = rows.fieldnames[0].lstrip("#")
        return {r["hmm_id"]: r for r in rows if r["hmm_id"] not in ("", "-")}


def read_faa_gz(path: Path) -> list[tuple[str, str]]:
    out, name, chunks = [], None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name:
                    out.append((name, "".join(chunks)))
                name, chunks = line[1:].split()[0], []
            elif line:
                chunks.append(line)
    if name:
        out.append((name, "".join(chunks)))
    return out


def seq_key(prot: str) -> str:
    return hashlib.blake2b(prot.encode(), digest_size=16).hexdigest()


def search(hmms, fams, sequences: dict[str, str], cpus: int) -> dict[str, tuple]:
    """key -> best passing (hmm_id, full, dom), or nothing if none passes."""
    if not sequences:
        return {}
    block = pyhmmer.easel.DigitalSequenceBlock(AMINO, [
        pyhmmer.easel.TextSequence(name=k.encode(), sequence=s).digitize(AMINO)
        for k, s in sequences.items()])
    best: dict[str, tuple] = {}
    for top_hits in pyhmmer.hmmsearch(hmms, block, cpus=cpus, Z=10000):
        acc = top_hits.query.accession
        acc = acc.decode() if isinstance(acc, bytes) else acc
        fam = fams[acc]
        tc1, tc2 = float(fam["hmm_tc1"]), float(fam["hmm_tc2"])
        for hit in top_hits:
            dom = max((d.score for d in hit.domains), default=float("-inf"))
            if hit.score < tc1 or dom < tc2:
                continue
            name = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
            if name not in best or hit.score > best[name][1]:
                best[name] = (acc, hit.score, dom)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--proteins", type=Path, default=Path("data/proteins"))
    ap.add_argument("--db", type=Path, default=Path("data/amrfinder_db"))
    ap.add_argument("--out", type=Path, default=Path("data/amr_hits"))
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    keep_awake()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.genomes / "manifest.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] in ("ok", "fallback")]
    rows.sort(key=lambda r: r["used"])
    rows = [r for r in rows if (args.proteins / f"{r['used']}.faa.gz").exists()]
    todo = [r for r in rows if not (args.out / f"{r['used']}.tsv.gz").exists()]
    n_done = len(rows) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows):,} genomes with proteins | {n_done:,} done "
          f"| {len(todo):,} to process | {args.cpus} threads", flush=True)
    if not todo:
        return

    fams = read_families(args.db / "fam.tsv")
    with pyhmmer.plan7.HMMFile(args.db / "AMR.LIB") as fh:
        hmms = list(fh)
    accs = {(h.accession.decode() if isinstance(h.accession, bytes) else h.accession)
            for h in hmms}
    missing = accs - fams.keys()
    if missing:
        sys.exit(f"{len(missing)} HMMs have no fam.tsv row, e.g. {sorted(missing)[:3]}")
    version = (args.db / "version.txt").read_text().strip()
    (args.out / "RUN_INFO.json").write_text(json.dumps({
        "amrfinder_db_version": version, "n_hmms": len(hmms),
        "pyhmmer": pyhmmer.__version__, "machine": platform.platform(),
        "processor": platform.processor(), "cpus": args.cpus,
        "method": "HMM step of AMRFinderPlus only (tc1/tc2 from fam.tsv, "
                  "best family per protein, reportable==0 dropped); no BLASTP"},
        indent=2))
    print(f"loaded {len(hmms)} AMR HMMs (database {version})", flush=True)

    seen: dict[str, tuple | None] = {}
    t0 = time.time()
    n_found = 0
    for b in range(0, len(todo), GENOMES_PER_BATCH):
        batch = todo[b:b + GENOMES_PER_BATCH]
        genomes, new = [], {}
        for r in batch:
            prots = read_faa_gz(args.proteins / f"{r['used']}.faa.gz")
            keyed = [(pid, seq_key(s)) for pid, s in prots]
            for (pid, k), (_, s) in zip(keyed, prots):
                if k not in seen and k not in new:
                    new[k] = s
            genomes.append((r["used"], keyed))
        found = search(hmms, fams, new, args.cpus)
        for k in new:
            seen[k] = found.get(k)

        for acc, keyed in genomes:
            out = io.StringIO()
            w = csv.writer(out, delimiter="\t", lineterminator="\n")
            w.writerow(FIELDS)
            for pid, k in keyed:
                hit = seen[k]
                if hit is None:
                    continue
                hmm_id, full, dom = hit
                f = fams[hmm_id]
                if f["reportable"] == "0":           # decoy family won
                    continue
                w.writerow([pid, f["node_id"], f["gene_symbol"], hmm_id,
                            round(full, 1), round(dom, 1), f["type"], f["subtype"],
                            f["class"], f["subclass"], f["reportable"]])
                n_found += 1
            write_gz_atomic(args.out / f"{acc}.tsv.gz", out.getvalue().encode())

        done = b + len(batch)
        per = (time.time() - t0) / done
        print(f"  {done:>6,}/{len(todo):,} genomes | {n_found:,} gene hits | "
              f"{per:.1f} s/genome | ~{per * (len(todo) - done) / 60:.0f} min left",
              flush=True)


if __name__ == "__main__":
    main()
