"""Fetch and parse BacDive strain records.

Raw records are cached to disk as JSON Lines so the API is hit once.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def fetch_range(start: int, stop: int, outfile: Path, batch: int = 100,
                pause: float = 0.2) -> int:
    """Fetch BacDive IDs in [start, stop) and append them to outfile as JSONL.

    Already-cached IDs are skipped, so this is safe to re-run after a crash.
    Returns the number of newly written records.
    """
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    if outfile.exists():
        with outfile.open() as fh:
            for line in fh:
                try:
                    seen.add(json.loads(line)["General"]["BacDive-ID"])
                except (json.JSONDecodeError, KeyError):
                    continue

    client = None
    written = 0
    with outfile.open("a") as fh:
        for lo in range(start, stop, batch):
            ids = [i for i in range(lo, min(lo + batch, stop)) if i not in seen]
            if not ids:
                continue
            if client is None:
                # imported here so the parsers below work without the package
                import bacdive
                client = bacdive.BacdiveClient()
                client.excludePredictions()   # keep measurements, drop ML guesses
            try:
                client.search(id=ids)
                for record in client.retrieve():
                    fh.write(json.dumps(record) + "\n")
                    written += 1
            except Exception as exc:
                print(f"batch {lo}: {type(exc).__name__}: {exc}")
            fh.flush()
            print(f"{lo:>7} .. {min(lo + batch, stop):>7}   total written {written}")
            time.sleep(pause)

    return written


def load_records(infile: Path):
    """Yield cached records one at a time."""
    with Path(infile).open() as fh:
        for line in fh:
            yield json.loads(line)


# ---------- field extraction ----------
# Every getter returns None / {} rather than raising, because most strains
# are missing most sections. Absence is itself a result for the audit.

def _section(record: dict, *keys):
    node = record
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
        if node is None:
            return None
    return node


def get_id(record: dict):
    return _section(record, "General", "BacDive-ID")


def get_taxonomy(record: dict) -> dict:
    tax = _section(record, "Name and taxonomic classification") or {}
    return {
        "phylum": tax.get("phylum"),
        "class": tax.get("class"),
        "order": tax.get("order"),
        "genus": tax.get("genus"),
        "species": tax.get("species"),
        "family": tax.get("family"),
        "is_type_strain": tax.get("type strain") == "yes",
    }


def get_genomes(record: dict) -> list[dict]:
    """[{accession, assembly_level, bvbrc, score}] — one row per assembly.

    Several assemblies can be listed for one strain, in no reliable order;
    use pick_best_genome() to choose one. Entries without an INSDC accession
    (BV-BRC / IMG only) are skipped, since genomes are fetched from NCBI.
    """
    seq = _section(record, "Sequence information") or {}
    rows = []
    for entry in _as_list(seq.get("Genome sequences")):
        if not isinstance(entry, dict):
            continue
        acc = entry.get("INSDC accession")
        if not acc:
            continue
        rows.append({
            "accession": acc,
            "assembly_level": entry.get("assembly level"),
            "bvbrc": entry.get("BV-BRC accession"),
            "score": entry.get("score"),
        })
    return rows


# Lower is better. Unknown levels sort last.
_LEVEL_RANK = {"complete": 0, "chromosome": 1, "scaffold": 2, "contig": 3}


def pick_best_genome(genomes: list[dict]) -> dict | None:
    """Choose one assembly per strain: highest BacDive score wins.

    BacDive's score (hub.dsmz.de/wiki/bacdive/genomes/) starts at 100 and
    deducts for: not in RefSeq (-25), GenBank suppressed (-50) or replaced
    (-30), contigs / 5, (100 - CheckM completeness), and CheckM
    contamination; floored at 0. It therefore already penalises
    fragmentation, missing genes, contamination and withdrawn records.

    Ties are broken by assembly level (complete first), then by accession,
    so the choice is identical on every run and machine.
    """
    ranked = rank_genomes(genomes)
    return ranked[0] if ranked else None


def rank_genomes(genomes: list[dict]) -> list[dict]:
    """All assemblies, best first, by the pick_best_genome() rule.

    The second entry is the fallback when the first cannot be downloaded.
    """
    def sort_key(g):
        score = g["score"] if isinstance(g["score"], (int, float)) else -1
        level = _LEVEL_RANK.get(g["assembly_level"], len(_LEVEL_RANK))
        return (-score, level, g["accession"])

    return sorted(genomes, key=sort_key)


def get_genome_accessions(record: dict) -> list[str]:
    """INSDC assembly accessions (GCA_...) for this strain, if any."""
    return [g["accession"] for g in get_genomes(record)]


def _as_list(node):
    if node is None:
        return []
    return node if isinstance(node, list) else [node]


def get_metabolite_utilization(record: dict) -> list[dict]:
    """[{metabolite, chebi, utilization, kind}] — one row per tested compound."""
    phys = _section(record, "Physiology and metabolism") or {}
    rows = []
    for entry in _as_list(phys.get("metabolite utilization")):
        if not isinstance(entry, dict):
            continue
        rows.append({
            "metabolite": entry.get("metabolite"),
            "chebi": entry.get("Chebi-ID") or entry.get("ChEBI"),
            "utilization": entry.get("utilization activity"),   # '+', '-', '+/-'
            "kind": entry.get("kind of utilization tested"),
        })
    return rows


def get_antibiotic_resistance(record: dict) -> list[dict]:
    """[{antibiotic, is_resistant, is_sensitive, concentration}].

    Entries carry 'is resistant' and/or 'is sensitive' as 'yes'/'no'; either
    may be absent, so both are kept rather than collapsed into one flag here.
    """
    phys = _section(record, "Physiology and metabolism") or {}
    rows = []
    for entry in _as_list(phys.get("antibiotic resistance")):
        if not isinstance(entry, dict):
            continue
        name = entry.get("metabolite")
        if not name:
            continue
        rows.append({
            "antibiotic": name,
            "is_resistant": entry.get("is resistant"),
            "is_sensitive": entry.get("is sensitive"),
            "concentration": entry.get("resistance conc."),
        })
    return rows


def get_antibiogram(record: dict) -> list[dict]:
    """[{antibiotic, zone_raw, medium}] — disc-diffusion inhibition zones in mm.

    Values are left as strings: they include ranges such as '10-12'.
    """
    phys = _section(record, "Physiology and metabolism") or {}
    skip = {"@ref", "medium", "incubation temperature", "oxygen condition",
            "incubation time", "ChEBI", "doi/url"}
    rows = []
    for entry in _as_list(phys.get("antibiogram")):
        if not isinstance(entry, dict):
            continue
        medium = entry.get("medium")
        for key, value in entry.items():
            if key in skip:
                continue
            rows.append({"antibiotic": key, "zone_raw": value, "medium": medium})
    return rows


def get_api_tests(record: dict) -> list[dict]:
    """[{panel, test, result}] from any API* strip section."""
    phys = _section(record, "Physiology and metabolism") or {}
    skip = {"@ref", "ChEBI", "doi/url", "type"}
    rows = []
    for panel, node in phys.items():
        if not panel.startswith("API"):
            continue
        for entry in _as_list(node):
            if not isinstance(entry, dict):
                continue
            for test, result in entry.items():
                if test in skip:
                    continue
                rows.append({"panel": panel, "test": test, "result": result})
    return rows
