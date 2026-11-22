"""Full audit of the cached BacDive dump.

Answers: which traits have enough strains, balanced enough classes, and wide
enough taxonomic spread to be modelled from genome sequence?

    python src/03_full_audit.py [path/to/raw_strains.jsonl]

Writes to data/:
    strain_summary.parquet        one row per strain
    trait_metabolite.csv          one row per compound
    trait_antibiotic.csv          one row per antibiotic
    labels_metabolite.parquet     (strain, metabolite, label) training pairs
    labels_antibiotic.parquet     (strain, antibiotic, label) training pairs
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bacdive_io as bio

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw_strains.jsonl")
OUT = Path("data")

# A trait needs at least this many strains, and at least this share of them in
# the minority class, to be worth modelling. Koblitz et al. used ~1000-2000
# strains per trait and suggested 500-1000 may be workable with Random Forest.
MIN_STRAINS = 500
MIN_MINORITY = 0.10
MIN_GENERA = 10


# --------------------------------------------------------------------------
# label normalisation
# --------------------------------------------------------------------------

def norm_utilization(value) -> bool | None:
    """BacDive utilization activity -> True / False / None (unusable).

    '+/-' is genuinely ambiguous and is dropped rather than guessed at.
    """
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v in {"+", "positive", "yes"}:
        return True
    if v in {"-", "negative", "no"}:
        return False
    return None            # '+/-', 'variable', '', anything unexpected


def norm_resistance(entry: dict) -> bool | None:
    """-> True (resistant) / False (sensitive) / None.

    Entries carry 'is resistant' and/or 'is sensitive'; prefer an explicit
    'yes' on either, and drop rows where the two contradict each other.
    """
    r = (entry.get("is_resistant") or "").strip().lower()
    s = (entry.get("is_sensitive") or "").strip().lower()
    if r == "yes" and s != "yes":
        return True
    if s == "yes" and r != "yes":
        return False
    if r == "no" and s == "":
        return False
    if s == "no" and r == "":
        return True
    return None            # both yes, both no, or neither


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------

def collect(raw: Path):
    """One pass over the dump.

    Returns (strain_rows, metabolite_obs, antibiotic_obs) where the *_obs are
    {(bacdive_id, analyte): [bool, ...]} — every observation kept, so that
    disagreement between sources is visible rather than silently resolved.
    """
    strain_rows = []
    met_obs: dict[tuple, list] = defaultdict(list)
    abx_obs: dict[tuple, list] = defaultdict(list)

    for n, rec in enumerate(bio.load_records(raw), 1):
        sid = bio.get_id(rec)
        if sid is None:
            continue
        tax = bio.get_taxonomy(rec)
        genomes = bio.get_genomes(rec)
        best = bio.pick_best_genome(genomes) or {}

        strain_rows.append({
            "bacdive_id": sid,
            **tax,
            "n_genomes": len(genomes),
            "accession": best.get("accession"),
            "assembly_level": best.get("assembly_level"),
            "genome_score": best.get("score"),
            "n_metabolite": len(bio.get_metabolite_utilization(rec)),
            "n_api": len(bio.get_api_tests(rec)),
            "n_resistance": len(bio.get_antibiotic_resistance(rec)),
            "n_antibiogram": len(bio.get_antibiogram(rec)),
        })

        for row in bio.get_metabolite_utilization(rec):
            label = norm_utilization(row["utilization"])
            if row["metabolite"] and label is not None:
                met_obs[(sid, row["metabolite"])].append(label)

        for row in bio.get_antibiotic_resistance(rec):
            label = norm_resistance(row)
            if row["antibiotic"] and label is not None:
                abx_obs[(sid, row["antibiotic"])].append(label)

        if n % 20000 == 0:
            print(f"  read {n:,} records")

    return strain_rows, met_obs, abx_obs


def resolve(obs: dict[tuple, list], analyte_col: str):
    """Collapse repeated observations to one label per (strain, analyte).

    Rule: unanimous observations are kept; strains where sources disagree are
    dropped and counted. Dropping is the conservative choice — a contradictory
    label is noise in training and, worse, noise in the test set.
    """
    rows, conflicts = [], 0
    for (sid, analyte), labels in obs.items():
        uniq = set(labels)
        if len(uniq) == 1:
            rows.append({
                "bacdive_id": sid,
                analyte_col: analyte,
                "label": labels[0],
                "n_obs": len(labels),
            })
        else:
            conflicts += 1
    return pd.DataFrame(rows), conflicts


def trait_table(labels: pd.DataFrame, strains: pd.DataFrame, analyte_col: str):
    """Per-analyte counts, restricted to strains that have a genome."""
    if labels.empty:
        return pd.DataFrame()

    with_genome = strains.loc[strains["n_genomes"] > 0,
                              ["bacdive_id", "genus", "family"]]
    df = labels.merge(with_genome, on="bacdive_id", how="inner")

    out = (df.groupby(analyte_col)
             .agg(n=("label", "size"),
                  n_pos=("label", "sum"),
                  n_genera=("genus", "nunique"),
                  n_families=("family", "nunique"))
             .reset_index())
    out["n_neg"] = out["n"] - out["n_pos"]
    out["minority_frac"] = out[["n_pos", "n_neg"]].min(axis=1) / out["n"]
    out["usable"] = ((out["n"] >= MIN_STRAINS) &
                     (out["minority_frac"] >= MIN_MINORITY) &
                     (out["n_genera"] >= MIN_GENERA))
    # Tie-break on the name so equal counts come out in the same order on
    # every machine; sorting on "n" alone leaves tie order to the sort algorithm.
    return out.sort_values(["n", analyte_col], ascending=[False, True])


def main():
    print(f"reading {RAW}")
    strain_rows, met_obs, abx_obs = collect(RAW)

    strains = pd.DataFrame(strain_rows)
    OUT.mkdir(exist_ok=True)
    strains.to_parquet(OUT / "strain_summary.parquet")

    has_genome = strains["n_genomes"] > 0
    print(f"\nstrains                 {len(strains):,}")
    print(f"with genome accession   {has_genome.sum():,} "
          f"({has_genome.mean():.0%})")
    print(f"type strains            {strains['is_type_strain'].sum():,}")
    print(f"distinct genera         {strains['genus'].nunique():,}")
    print()
    for col, label in [("n_metabolite", "metabolite utilization"),
                       ("n_api", "API tests"),
                       ("n_resistance", "antibiotic resistance"),
                       ("n_antibiogram", "antibiogram")]:
        any_ = (strains[col] > 0)
        print(f"{label:<24} any {any_.sum():>7,}   "
              f"with genome {(any_ & has_genome).sum():>7,}")

    for obs, col, name in [(met_obs, "metabolite", "metabolite"),
                           (abx_obs, "antibiotic", "antibiotic")]:
        labels, conflicts = resolve(obs, col)
        print(f"\n=== {name} ===")
        print(f"(strain, {col}) pairs   {len(labels):,}"
              f"   dropped for conflict {conflicts:,}")
        if labels.empty:
            continue
        labels.to_parquet(OUT / f"labels_{name}.parquet")

        table = trait_table(labels, strains, col)
        table.to_csv(OUT / f"trait_{name}.csv", index=False)
        print(f"distinct {col}s        {len(table):,}"
              f"   usable {table['usable'].sum():,}")
        cols = [col, "n", "n_pos", "n_neg", "minority_frac",
                "n_genera", "n_families", "usable"]
        print(table[cols].head(25).to_string(index=False,
                                             float_format="%.2f"))


if __name__ == "__main__":
    main()
