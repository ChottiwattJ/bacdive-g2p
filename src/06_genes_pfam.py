"""Find genes (Prodigal) and scan the proteins against Pfam, genome by genome.

    python src/06_genes_pfam.py                 # every genome in data/genomes
    python src/06_genes_pfam.py --limit 3       # test on a few
    caffeinate -i python src/06_genes_pfam.py   # macOS: keep the Mac awake

Two machines: run one normally and the other with --reverse. They work from
opposite ends of the same sorted list and meet wherever their speeds put
them; stop both when their finished counts add up to the total, then copy
one machine's data/pfam_hits and data/proteins into the other's. Results
are deterministic, so a genome done on both is identical.

Input: the genomes listed (status ok / fallback) in <genomes>/manifest.csv,
which 05_download_genomes.py writes. Each machine processes the genomes it
downloaded itself.

Output, per genome (written atomically; finished genomes are skipped on
restart, so the run can be stopped and resumed at any time):
    data/proteins/<acc>.faa.gz     predicted proteins (needed later for ESM-2)
        header: >protein_id start end strand
        protein_id = <acc>|<contig index>_<gene index>
    data/pfam_hits/<acc>.tsv.gz    one row per (protein, Pfam family) hit
        protein_id, pfam, score, n_domains, env_from, env_to
        (bit score of the protein against the family, number of included
        domains, and the envelope of the best domain on the protein)
        NOTE: rows with n_domains == 0 passed Pfam's whole-sequence GA
        threshold but no single domain passed the domain GA threshold.
        Pfam's own convention does not count those; the presence/absence
        table should require n_domains >= 1. They are kept here as raw data.
    data/pfam_hits/RUN_INFO.json   tool versions, Pfam release + checksum,
                                   machine, so separate machines can be checked

Method
- Prodigal (pyrodigal), single-genome mode: trained on each genome's own
  sequence, translation table 11. Genomes under 100 kb fall back to
  metagenome mode, because Prodigal needs enough sequence to train.
  (Known limitation: table-4 organisms such as Mycoplasma are called with
  table 11.)
- Pfam 39.0 HMMs with hmmsearch (pyhmmer), Pfam's curated gathering (GA)
  thresholds, default HMMER filters.
- Identical protein sequences are scanned once and the result reused,
  which gives exactly the same output as scanning every copy.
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
import pyrodigal

sys.path.insert(0, str(Path(__file__).parent))
from runtime import keep_awake, write_gz_atomic  # noqa: E402

AMINO = pyhmmer.easel.Alphabet.amino()
GENOMES_PER_BATCH = 8         # one hmmsearch call per batch; resume granularity


# ------------------------------------------------------------ gene calling ---

def read_fasta_gz(path: Path) -> list[tuple[str, bytes]]:
    contigs, name, chunks = [], None, []
    with gzip.open(path, "rb") as fh:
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
    return contigs


def call_genes(acc: str, contigs: list[tuple[str, bytes]]):
    """-> list of (protein_id, start, end, strand, protein sequence)."""
    total = sum(len(seq) for _, seq in contigs)
    if total >= 100_000:
        finder = pyrodigal.GeneFinder()
        finder.train(*(seq for _, seq in contigs))
    else:
        finder = pyrodigal.GeneFinder(meta=True)
    proteins = []
    for ci, (_, seq) in enumerate(contigs):
        for gi, gene in enumerate(finder.find_genes(seq)):
            prot = gene.translate().rstrip("*")
            if prot:
                proteins.append((f"{acc}|{ci}_{gi}", gene.begin, gene.end,
                                 gene.strand, prot))
    return proteins


def faa_bytes(proteins) -> bytes:
    out = io.StringIO()
    for pid, start, end, strand, prot in proteins:
        out.write(f">{pid} {start} {end} {strand}\n")
        for i in range(0, len(prot), 80):
            out.write(prot[i:i + 80] + "\n")
    return out.getvalue().encode()


# --------------------------------------------------------------- Pfam scan ---

def seq_key(prot: str) -> str:
    return hashlib.blake2b(prot.encode(), digest_size=16).hexdigest()


def scan_unique(hmms, sequences: dict[str, str], cpus: int,
                callback=None) -> dict[str, list]:
    """hmmsearch every HMM against the unique sequences.

    sequences: key -> protein. Returns key -> [(pfam, score, n_dom, from, to)].
    callback(hmm, n_hmms), if given, is called after each HMM (progress).
    """
    if not sequences:
        return {}
    block = pyhmmer.easel.DigitalSequenceBlock(AMINO, [
        pyhmmer.easel.TextSequence(name=k.encode(), sequence=s).digitize(AMINO)
        for k, s in sequences.items()])
    hits: dict[str, list] = {}
    for top_hits in pyhmmer.hmmsearch(hmms, block, cpus=cpus, callback=callback,
                                      bit_cutoffs="gathering"):
        acc = top_hits.query.accession
        acc = (acc.decode() if isinstance(acc, bytes) else acc).split(".")[0]
        for hit in top_hits:
            if not hit.included:
                continue
            doms = [d for d in hit.domains if d.included]
            best = max(doms, key=lambda d: d.score) if doms else None
            name = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
            hits.setdefault(name, []).append((
                acc, round(hit.score, 1), len(doms),
                best.env_from if best else "", best.env_to if best else ""))
    return hits


def hits_tsv_bytes(proteins, key_of, hits) -> bytes:
    out = io.StringIO()
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(["protein_id", "pfam", "score", "n_domains", "env_from", "env_to"])
    for pid, *_rest, prot in proteins:
        for row in hits.get(key_of[pid], []):
            w.writerow([pid, *row])
    return out.getvalue().encode()


# -------------------------------------------------------------------- main ---

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--proteins", type=Path, default=Path("data/proteins"))
    ap.add_argument("--hits", type=Path, default=Path("data/pfam_hits"))
    ap.add_argument("--pfam", type=Path, default=Path("data/pfam/Pfam-A.hmm"))
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reverse", action="store_true",
                    help="process from the end of the list backwards, so a "
                         "second machine can work towards the first one")
    ap.add_argument("--no-dedup", action="store_true",
                    help="scan every protein copy (for checking dedup only)")
    args = ap.parse_args()

    keep_awake()
    args.proteins.mkdir(parents=True, exist_ok=True)
    args.hits.mkdir(parents=True, exist_ok=True)

    with (args.genomes / "manifest.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] in ("ok", "fallback")]
    rows.sort(key=lambda r: r["used"], reverse=args.reverse)
    todo = [r for r in rows if not (args.hits / f"{r['used']}.tsv.gz").exists()]
    n_done = len(rows) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows):,} genomes in manifest | {n_done:,} done "
          f"| {len(todo):,} to process | {args.cpus} threads", flush=True)
    if not todo:
        return

    info = {"pyhmmer": pyhmmer.__version__, "pyrodigal": pyrodigal.__version__,
            "pfam_file": str(args.pfam), "pfam_md5": file_md5(args.pfam),
            "pfam_version_file": None, "machine": platform.platform(),
            "processor": platform.processor(), "cpus": args.cpus,
            "dedup": not args.no_dedup}
    ver = args.pfam.parent / "Pfam.version.gz"
    if ver.exists():
        info["pfam_version_file"] = gzip.open(ver, "rt").read()
    (args.hits / "RUN_INFO.json").write_text(json.dumps(info, indent=2))

    t = time.time()
    with pyhmmer.plan7.HMMFile(args.pfam) as fh:
        hmms = list(fh)
    print(f"loaded {len(hmms):,} Pfam HMMs in {time.time() - t:.0f} s", flush=True)

    seen: dict[str, list] = {}          # sequence key -> hits (dedup cache)
    n_prot = n_scanned = 0
    t0 = time.time()
    for b in range(0, len(todo), GENOMES_PER_BATCH):
        batch = todo[b:b + GENOMES_PER_BATCH]
        genomes = []                    # (acc, proteins, key_of)
        new: dict[str, str] = {}        # unique sequences not seen before
        for r in batch:
            acc = r["used"]
            proteins = call_genes(acc, read_fasta_gz(args.genomes / r["file"]))
            key_of = {}
            for pid, *_rest, prot in proteins:
                k = pid if args.no_dedup else seq_key(prot)
                key_of[pid] = k
                if k not in seen and k not in new:
                    new[k] = prot
            genomes.append((acc, proteins, key_of))
            n_prot += len(proteins)

        found = scan_unique(hmms, new, args.cpus)
        for k in new:
            seen[k] = found.get(k, [])
        n_scanned += len(new)

        for acc, proteins, key_of in genomes:
            write_gz_atomic(args.proteins / f"{acc}.faa.gz", faa_bytes(proteins))
            write_gz_atomic(args.hits / f"{acc}.tsv.gz",
                            hits_tsv_bytes(proteins, key_of, seen))

        done = b + len(batch)
        per = (time.time() - t0) / done
        print(f"  {done:>6,}/{len(todo):,} genomes | proteins {n_prot:,}, "
              f"scanned {n_scanned:,} ({1 - n_scanned / max(n_prot, 1):.1%} "
              f"deduplicated) | {per:.0f} s/genome | "
              f"~{per * (len(todo) - done) / 3600:.1f} h left", flush=True)


if __name__ == "__main__":
    main()
