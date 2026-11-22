"""Download genome DNA (FASTA) from NCBI for a list of BacDive-chosen accessions.

    python src/05_download_genomes.py                       # AMR arm, whole list
    python src/05_download_genomes.py --slice 0:0.55        # this machine's share
    python src/05_download_genomes.py --accessions data/accessions.txt

Safe to stop and restart at any point: every genome is written atomically and
recorded in the manifest, and accessions already in the manifest are skipped.

Writes
    <out>/<GCA_xxxxxxxxx.v>.fna.gz   one gzipped genome per strain
    <out>/manifest.csv               one row per requested accession:
        bacdive_id, requested, used, status, reason, n_contigs, total_bp, file
        status: ok | fallback (a lower-ranked assembly of the same strain was
        used) | failed (nothing could be downloaded)

Why the extra steps
- BacDive stores accessions without a version suffix (GCA_000425045), and
  NCBI's download endpoint rejects those. The report endpoint accepts them and
  returns the current version, so every batch is resolved first.
- Withdrawn or suppressed assemblies happen. The strain's next-best assembly
  (same ranking as bacdive_io.pick_best_genome) is tried instead, and the
  switch is recorded, because the count lost belongs in the methods.
- The manifest, not strain_summary.parquet, is the record of which genome was
  actually used for each strain.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bacdive_io as bio  # noqa: E402

API = "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/"
BATCH = 20               # genomes per request; ~20-60 MB per zip
PAUSE = 0.4              # NCBI allows 5 requests/s without an API key
FIELDS = ["bacdive_id", "requested", "used", "status", "reason",
          "n_contigs", "total_bp", "file"]


# ---------------------------------------------------------------- network ---

def _get(url: str, timeout: int = 300) -> bytes:
    """GET with retries and backoff; honours HTTP 429 (rate limited)."""
    headers = {"User-Agent": "python-urllib"}
    if os.environ.get("NCBI_API_KEY"):          # optional: raises the rate limit
        headers["api-key"] = os.environ["NCBI_API_KEY"]
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            time.sleep(PAUSE)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            wait = int(exc.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            wait = 10 * (attempt + 1)
        time.sleep(wait)
    raise RuntimeError(f"giving up after retries: {url[:120]}")


def resolve_versions(accessions: list[str]) -> dict[str, str]:
    """Unversioned GCA -> current versioned GCA. Missing ones are left out."""
    path = urllib.parse.quote(",".join(accessions), safe="")
    try:
        data = json.loads(_get(f"{API}{path}/dataset_report?page_size=1000"))
    except urllib.error.HTTPError:
        return {}
    out = {}
    for rep in data.get("reports", []):
        versioned = rep.get("accession", "")
        out[versioned.split(".")[0]] = versioned
    return out


def download_batch(versioned: list[str]) -> dict[str, bytes]:
    """Versioned GCA -> raw FASTA bytes, for those NCBI actually returned."""
    path = urllib.parse.quote(",".join(versioned), safe="")
    try:
        blob = _get(f"{API}{path}/download?include_annotation_type=GENOME_FASTA",
                    timeout=900)
        zf = zipfile.ZipFile(io.BytesIO(blob))
    except (urllib.error.HTTPError, zipfile.BadZipFile):
        return {}
    wanted, out = set(versioned), {}
    for name in zf.namelist():
        # ncbi_dataset/data/<ACCESSION>/<ACCESSION>_<asm>_genomic.fna
        parts = name.split("/")
        if len(parts) == 4 and parts[3].endswith(".fna") and parts[2] in wanted:
            out[parts[2]] = zf.read(name)
    return out


# -------------------------------------------------------------- local I/O ---

def fasta_stats(raw: bytes) -> tuple[int, int]:
    n_contigs = raw.count(b">")
    total_bp = sum(len(line) for line in raw.splitlines()
                   if line and not line.startswith(b">"))
    return n_contigs, total_bp


def save_genome(out_dir: Path, versioned: str, raw: bytes) -> str:
    """Write <versioned>.fna.gz atomically: a crash never leaves half a file."""
    final = out_dir / f"{versioned}.fna.gz"
    tmp = final.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(raw)
    tmp.replace(final)
    return final.name


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {row["requested"]: row for row in csv.DictReader(fh)}


def append_manifest(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def keep_awake() -> None:
    """Stop Windows from sleeping while this process runs (no-op elsewhere;
    on macOS run the script under `caffeinate -i`)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def fallback_candidates(raw_jsonl: Path, bacdive_ids: set[int]) -> dict[int, list[str]]:
    """bacdive_id -> its assemblies, best first (same rule as the audit)."""
    out = {}
    for rec in bio.load_records(raw_jsonl):
        sid = bio.get_id(rec)
        if sid in bacdive_ids:
            out[sid] = [g["accession"] for g in bio.rank_genomes(bio.get_genomes(rec))]
            if len(out) == len(bacdive_ids):
                break
    return out


# ------------------------------------------------------------------- main ---

def parse_slice(text: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in text.split(":"))
    if not 0 <= lo < hi <= 1:
        raise argparse.ArgumentTypeError("slice must be lo:hi with 0 <= lo < hi <= 1")
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--accessions", type=Path, default=Path("data/accessions_amr.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/genomes"))
    ap.add_argument("--slice", type=parse_slice, default=(0.0, 1.0),
                    help="this machine's share of the list, e.g. 0:0.55")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N of the slice (for testing)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--raw", type=Path, default=Path("data/raw_strains.jsonl"))
    args = ap.parse_args()

    keep_awake()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.csv"

    # The list is sorted, so every machine sees the same order and a slice
    # means the same genomes everywhere.
    accs = sorted(set(args.accessions.read_text().split()))
    lo, hi = args.slice
    accs = accs[int(lo * len(accs)):int(hi * len(accs))]
    if args.limit:
        accs = accs[:args.limit]

    strains = pd.read_parquet("data/strain_summary.parquet",
                              columns=["bacdive_id", "accession"])
    acc_to_id = dict(zip(strains["accession"], strains["bacdive_id"]))

    done = read_manifest(manifest_path)
    if args.retry_failed:
        done = {k: v for k, v in done.items() if v["status"] != "failed"}
    todo = [a for a in accs if a not in done]
    print(f"{len(accs):,} accessions in slice {lo}:{hi} | "
          f"{len(accs) - len(todo):,} already done | {len(todo):,} to fetch",
          flush=True)

    failed: list[tuple[str, str]] = []           # (requested, reason)
    t0 = time.time()
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        versions = resolve_versions(batch)
        fetched = download_batch(list(versions.values())) if versions else {}
        for acc in batch:
            v = versions.get(acc)
            if v is None:
                failed.append((acc, "not found at NCBI"))
            elif v not in fetched:
                failed.append((acc, f"{v}: no FASTA returned"))
            else:
                n_contigs, total_bp = fasta_stats(fetched[v])
                append_manifest(manifest_path, {
                    "bacdive_id": acc_to_id.get(acc), "requested": acc,
                    "used": v, "status": "ok", "reason": "",
                    "n_contigs": n_contigs, "total_bp": total_bp,
                    "file": save_genome(args.out, v, fetched[v])})
        n = min(i + BATCH, len(todo))
        rate = n / max(time.time() - t0, 1e-9)
        print(f"  {n:>6,}/{len(todo):,}  failed so far {len(failed)}  "
              f"~{(len(todo) - n) / rate / 60:.0f} min left", flush=True)

    if failed:
        print(f"\n{len(failed)} failed; trying each strain's next-best assembly",
              flush=True)
        ids = {acc_to_id[a] for a, _ in failed if a in acc_to_id}
        candidates = fallback_candidates(args.raw, ids)
        for acc, reason in failed:
            sid = acc_to_id.get(acc)
            row = {"bacdive_id": sid, "requested": acc, "used": "",
                   "status": "failed", "reason": reason,
                   "n_contigs": "", "total_bp": "", "file": ""}
            for alt in candidates.get(sid, []):
                if alt == acc:
                    continue
                v = resolve_versions([alt]).get(alt)
                got = download_batch([v]) if v else {}
                if v in got:
                    n_contigs, total_bp = fasta_stats(got[v])
                    row.update(used=v, status="fallback",
                               reason=f"{reason}; used next-best {alt}",
                               n_contigs=n_contigs, total_bp=total_bp,
                               file=save_genome(args.out, v, got[v]))
                    break
            append_manifest(manifest_path, row)
            print(f"  {acc}: {row['status']} ({row['reason']})", flush=True)

    rows = read_manifest(manifest_path)
    status = pd.Series([r["status"] for r in rows.values()]).value_counts()
    print(f"\nmanifest: {len(rows):,} rows | {status.to_dict()}")


if __name__ == "__main__":
    main()
