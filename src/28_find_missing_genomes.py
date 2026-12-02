"""Find genomes for the labelled strains BacDive has no genome for.

    python src/28_find_missing_genomes.py            (g2p env; ~2 min)

Why (27, NOTES step 12): 5,870 strains carry a BacDive label for one of the
8 scored drugs, but only 2,244 are modelled - the other 3,626 have no genome
linked in their BacDive record. Only 9% of those are type strains, against
86% of the ones we model, so they are exactly the second-and-third strain
per species that the ceiling check says we are short of.

Method. BacDive records name the strain's culture collection deposits
(DSM 21000, ATCC 49717, CIP 103668, ...), and GTDB's metadata carries
NCBI's strain identifiers for every genome it has placed. Both sides are
reduced to a set of normalised deposit codes (collection + number) and
matched, requiring the genus to agree as well. That is an exact
identifier match, not a name search.

Two earlier approaches were tried and rejected, recorded here so they are
not tried again:
- NCBI `assembly` esearch for "<organism> AND <collection number>": the
  assembly index does not carry collection numbers. On a control of
  strains that certainly have genomes it found 2/45.
- NCBI `biosample` esearch: finds the strain (43/45 on the same control)
  but a BioSample is not a genome - the hits had no assembly linked.

Inputs
    data/raw_strains.jsonl, data/labels_antibiotic.parquet,
    data/dataset_antibiotic.parquet, data/strain_summary.parquet
    data/gtdb/bac120_metadata.tsv.gz, data/gtdb/ar53_metadata.tsv.gz
        (289 MB + 7 MB from data.gtdb.ecogenomic.org/releases/latest/)

Writes
    data/missing_strains.csv    every labelled strain with no genome, and
                                the deposit codes found in its record
    data/found_genomes.csv      bacdive_id, accession, matched code, species,
                                assembly level, CheckM completeness
    data/accessions_extra.txt   accessions for 05_download_genomes.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sel = importlib.import_module("04_select_targets")

COLL = ("DSM|DSMZ|ATCC|JCM|NCTC|CIP|LMG|NBRC|CCUG|KCTC|NCIMB|CECT|IFO|BCRC|"
        "NRRL|CGMCC|VKM|KACC|MTCC|CCM|NCCB|CBS|IAM|NCAIM|CCTCC|JCM|NCIB|"
        "NCDO|VPI|CCRC|AJ|KCCM|BCRC")
PAT = re.compile(rf"\b({COLL})[ \-:]?([0-9][0-9A-Za-z\-\.]*)", re.I)
MIN_COMPLETE, MAX_CONTAM = 90.0, 5.0          # same spirit as the BacDive picks


def designations(text: str) -> set[str]:
    """normalised bare strain designations: 'Lhet-2' -> 'LHET2'. Only tokens
    of 4+ characters that mix letters and digits, which is specific enough to
    match on when the species also agrees."""
    out = set()
    if not isinstance(text, str):
        return out
    for tok in re.split(r"[\s,;/()\[\]=]+", text):
        t = re.sub(r"[^A-Za-z0-9]", "", tok).upper()
        if (4 <= len(t) <= 14 and any(c.isdigit() for c in t)
                and any(c.isalpha() for c in t)):
            out.add(t)
    return out


def species2(name: str) -> str:
    return " ".join(str(name or "").split()[:2]).lower()


def codes(text: str) -> set[str]:
    """normalised deposit codes in a string: 'DSM 21000' -> 'DSM21000'"""
    out = set()
    for m in PAT.finditer(text):
        coll = m.group(1).upper().replace("DSMZ", "DSM")
        num = m.group(2).strip(".-").upper()
        if num and len(num) < 12:
            out.add(f"{coll}{num}")
    return out


def walk(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def build_missing() -> pd.DataFrame:
    st = pd.read_parquet("data/strain_summary.parquet").set_index("bacdive_id")
    raw = pd.read_parquet("data/labels_antibiotic.parquet")
    ds = pd.read_parquet("data/dataset_antibiotic.parquet")
    raw["analyte_norm"] = raw.antibiotic.map(sel.normalise_name)
    n_lab = (raw[raw.analyte_norm.isin(sorted(ds.analyte_norm.unique()))]
             .groupby("bacdive_id").size())
    want = set(n_lab.index) - set(ds.bacdive_id)
    have_species = set(ds.species)

    rows = []
    for line in open("data/raw_strains.jsonl", encoding="utf-8"):
        r = json.loads(line)
        bid = r.get("bacdive_id") or r.get("General", {}).get("BacDive-ID")
        if bid not in want:
            continue
        cs = set()
        for s in walk(r):
            cs |= codes(s)
        name = r.get("Name and taxonomic classification", {})
        rows.append({
            "bacdive_id": bid,
            "species": st.at[bid, "species"] if bid in st.index else None,
            "genus": st.at[bid, "genus"] if bid in st.index else None,
            "is_type_strain": st.at[bid, "is_type_strain"] if bid in st.index else None,
            "n_labels": int(n_lab.get(bid, 0)),
            "designation": name.get("strain designation") if isinstance(name, dict) else None,
            "codes": ";".join(sorted(cs)),
        })
    df = pd.DataFrame(rows)
    df["species_we_have"] = df.species.isin(have_species)
    return df


def scan_gtdb(paths: list[Path], wanted: set[str], want_desig: set[tuple[str, str]]):
    """GTDB rows that hit one of our deposit codes, or (species, designation)."""
    hits = []
    seen = 0
    for p in paths:
        if not p.exists():
            print(f"  missing {p} - skipped", flush=True)
            continue
        with gzip.open(p, "rt", encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            cols = rd.fieldnames or []
            idc = [c for c in ("ncbi_strain_identifiers", "ncbi_isolate",
                               "ncbi_infraspecific_name") if c in cols]
            for r in rd:
                seen += 1
                cs, ds_ = set(), set()
                for c in idc:
                    v = r.get(c) or ""
                    if v and v not in ("none", "na"):
                        cs |= codes(v)
                        ds_ |= designations(v)
                sp = species2(r.get("ncbi_organism_name", ""))
                got = cs & wanted
                hit_d = {(sp, d) for d in ds_} & want_desig
                if got or hit_d:
                    hits.append({
                        "desig_hits": hit_d,
                        "accession": r.get("accession", "").removeprefix("RS_")
                                      .removeprefix("GB_"),
                        "genbank": r.get("ncbi_genbank_assembly_accession", ""),
                        "codes": cs,
                        "organism": r.get("ncbi_organism_name", ""),
                        "gtdb_species": (r.get("gtdb_taxonomy", "").split(";s__")[-1]),
                        "level": r.get("ncbi_assembly_level", ""),
                        "completeness": float(r.get("checkm2_completeness")
                                              or r.get("checkm_completeness") or 0),
                        "contamination": float(r.get("checkm2_contamination")
                                               or r.get("checkm_contamination") or 0),
                    })
                if seen % 200_000 == 0:
                    print(f"  scanned {seen:,} GTDB genomes, {len(hits):,} candidates",
                          flush=True)
    print(f"  scanned {seen:,} GTDB genomes, {len(hits):,} candidates", flush=True)
    return hits


def control(gtdb: Path):
    """Recall check: run the same matching on the strains BacDive DID link a
    genome for. They certainly have one, so whatever fraction we miss is the
    method's blind spot, not an absent genome."""
    ds = pd.read_parquet("data/dataset_antibiotic.parquet").drop_duplicates("bacdive_id")
    info = ds.set_index("bacdive_id")
    want = set(ds.bacdive_id)
    code_to, desig_to, n_with = defaultdict(list), defaultdict(list), 0
    for line in open("data/raw_strains.jsonl", encoding="utf-8"):
        r = json.loads(line)
        bid = r.get("bacdive_id") or r.get("General", {}).get("BacDive-ID")
        if bid not in want:
            continue
        cs = set()
        for s in walk(r):
            cs |= codes(s)
        if cs:
            n_with += 1
        for c in cs:
            code_to[c].append(bid)
        nm = r.get("Name and taxonomic classification", {})
        sp = species2(info.at[bid, "species"])
        for d in designations(nm.get("strain designation") if isinstance(nm, dict) else ""):
            desig_to[(sp, d)].append(bid)
    print(f"control: {len(want):,} modelled strains, {n_with:,} with a deposit code")
    hits = scan_gtdb([gtdb / "bac120_metadata.tsv.gz", gtdb / "ar53_metadata.tsv.gz"],
                     set(code_to), set(desig_to))
    found, right = set(), 0
    acc_of = {b: str(a).split(".")[0] for b, a in info.accession.items()}
    for h in hits:
        gca = (h["genbank"] or h["accession"]).split(".")[0].replace("GCF_", "GCA_")
        for c in h["codes"] & set(code_to):
            for b in code_to[c]:
                found.add(b)
                right += acc_of.get(b) == gca
        for k in h["desig_hits"]:
            found.update(desig_to[k])
    print(f"\nCONTROL: matched {len(found):,} of {n_with:,} strains that have a "
          f"deposit code = {len(found) / max(n_with, 1):.0%} recall")
    r = len(found) / max(n_with, 1)
    print(f"  {right:,} of those matches landed on the very accession BacDive chose")
    print(f"  recall {r:.0%} means we miss {1 - r:.0%} of the genomes that DO exist,"
          f" so divide any count of found genomes by {r:.2f} to estimate how many"
          f" are really out there. It does NOT say an unmatched strain has no"
          f" genome - that depends on how many of them were sequenced at all.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtdb", type=Path, default=Path("data/gtdb"))
    ap.add_argument("--control", action="store_true",
                    help="measure recall on strains that certainly have a genome")
    args = ap.parse_args()
    if args.control:
        return control(args.gtdb)

    print("building the list of labelled strains with no genome ...", flush=True)
    miss = build_missing()
    miss.to_csv("data/missing_strains.csv", index=False, lineterminator="\n")
    with_codes = miss[miss.codes != ""]
    print(f"{len(miss):,} strains | {len(with_codes):,} have a deposit code | "
          f"{miss.species_we_have.sum():,} in a species we already have | "
          f"{miss.n_labels.sum():,} labels at stake")

    code_to_strain = defaultdict(list)
    for _, r in with_codes.iterrows():
        for c in r.codes.split(";"):
            code_to_strain[c].append(r.bacdive_id)
    desig_to_strain = defaultdict(list)
    for _, r in miss.iterrows():
        sp = species2(r.species)
        for d in designations(r.designation):
            if sp:
                desig_to_strain[(sp, d)].append(r.bacdive_id)
    print(f"{len(code_to_strain):,} distinct deposit codes and "
          f"{len(desig_to_strain):,} (species, designation) pairs to look for\n")

    print("scanning GTDB metadata ...", flush=True)
    hits = scan_gtdb([args.gtdb / "bac120_metadata.tsv.gz",
                      args.gtdb / "ar53_metadata.tsv.gz"],
                     set(code_to_strain), set(desig_to_strain))

    info = miss.set_index("bacdive_id")
    best: dict[int, dict] = {}
    for h in hits:
        cand = [(bid, c, "deposit code") for c in h["codes"] & set(code_to_strain)
                for bid in code_to_strain[c]]
        cand += [(bid, k[1], "designation") for k in h["desig_hits"]
                 for bid in desig_to_strain[k]]
        for bid, c, how in cand:
            genus = str(info.at[bid, "genus"] or "")
            org = h["organism"] or h["gtdb_species"]
            if genus and genus.split()[0] not in org:          # guard: same genus
                continue
            if h["completeness"] < MIN_COMPLETE or h["contamination"] > MAX_CONTAM:
                continue
            prev = best.get(bid)
            rank = (how == "deposit code", h["level"] == "Complete Genome",
                    h["level"] == "Chromosome", h["completeness"])
            if prev is None or rank > prev["_rank"]:
                best[bid] = {"bacdive_id": bid, "accession": h["accession"],
                             "genbank": h["genbank"],
                             "matched_code": c, "matched_by": how, "organism": org,
                             "level": h["level"],
                             "completeness": h["completeness"],
                             "contamination": h["contamination"], "_rank": rank}

    out = pd.DataFrame(best.values())
    if out.empty:
        print("\nno matches")
        return
    out = out.drop(columns="_rank")
    out["species"] = out.bacdive_id.map(info.species)
    out["species_we_have"] = out.bacdive_id.map(info.species_we_have)
    out["n_labels"] = out.bacdive_id.map(info.n_labels)
    out = out.sort_values("bacdive_id")
    # GTDB names a genome by its RefSeq accession when it has one; 05 (and
    # BacDive) work in GenBank accessions. GTDB carries both, so take its
    # GenBank column and fall back to the digits, which the two share.
    gb = out.genbank.fillna("").str.strip()
    out["gca"] = gb.where(gb.str.startswith("GCA_"),
                          out.accession.str.replace("^GCF_", "GCA_", regex=True))
    out["gca"] = out.gca.str.split(".").str[0]
    out.to_csv("data/found_genomes.csv", index=False, float_format="%.2f",
               lineterminator="\n")
    Path("data/accessions_extra.txt").write_text("\n".join(sorted(set(out.gca))) + "\n")

    print(f"\nfound a genome for {len(out):,} of {len(miss):,} strains "
          f"({len(out) / len(miss):.0%}); {len(out) / max(len(with_codes), 1):.0%} "
          f"of those that have a deposit code")
    print(f"  in a species we already have: {int(out.species_we_have.sum()):,}")
    print(f"  labels they add:              {int(out.n_labels.sum()):,}")
    print(f"  matched by:     "
          + ", ".join(f"{k} {v}" for k, v in out.matched_by.value_counts().items()))
    print(f"  assembly level: "
          + ", ".join(f"{k} {v}" for k, v in out.level.value_counts().items()))
    print("\nwrote data/found_genomes.csv, data/accessions_extra.txt and "
          "data/missing_strains.csv")
    print("next: python src/05_download_genomes.py --accessions data/accessions_extra.txt "
          "--out data/genomes")


if __name__ == "__main__":
    main()
