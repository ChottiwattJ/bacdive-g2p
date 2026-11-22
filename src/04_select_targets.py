"""Pick target traits and emit the genome accession list to download.

    python src/04_select_targets.py

Reads the audit outputs, applies the selection rules, and writes:
    data/targets_metabolite.csv   chosen compounds
    data/targets_antibiotic.csv   chosen antibiotics
    data/accessions.txt           one INSDC accession per line, for NCBI
    data/dataset_metabolite.parquet  (bacdive_id, accession, metabolite, label)
    data/dataset_antibiotic.parquet  same for antibiotics
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT = Path("data")

# Selection rules. Deliberately stricter than the audit thresholds: the audit
# asked "what is modellable at all", this asks "what goes in the study".
MIN_STRAINS = 800        # enough for a held-out-genus split to mean something
MIN_MINORITY = 0.15      # below this, a majority-class baseline is hard to beat
MIN_GENERA = 50          # cross-genus generalisation is the whole question
MAX_TRAITS = 30          # keep the multiple-comparison surface manageable


def normalise_name(name: str) -> str:
    """Case-fold and strip. Does NOT merge stereoisomers or near-synonyms.

    'Lincomycin' -> 'lincomycin' is safe. 'glucose' vs 'D-glucose' is left
    alone: whether those are the same assay is a biological judgement, not a
    string operation, and merging them silently would hide it.
    """
    return name.strip().lower()


def select(trait_csv: Path, analyte_col: str) -> pd.DataFrame:
    df = pd.read_csv(trait_csv)
    df["analyte_norm"] = df[analyte_col].map(normalise_name)

    # merge rows that differ only by case
    merged = (df.groupby("analyte_norm")
                .agg(n=("n", "sum"), n_pos=("n_pos", "sum"),
                     n_neg=("n_neg", "sum"),
                     n_genera=("n_genera", "max"),
                     n_families=("n_families", "max"),
                     raw_names=(analyte_col, lambda s: " | ".join(sorted(s))))
                .reset_index())
    merged["minority_frac"] = (merged[["n_pos", "n_neg"]].min(axis=1)
                               / merged["n"])

    keep = merged[(merged["n"] >= MIN_STRAINS) &
                  (merged["minority_frac"] >= MIN_MINORITY) &
                  (merged["n_genera"] >= MIN_GENERA)]
    # Tie-break on the name: without it, a tie at the MAX_TRAITS cutoff would
    # let the sort algorithm, not a rule, decide which compound is selected.
    return (keep.sort_values(["n", "analyte_norm"], ascending=[False, True])
                .head(MAX_TRAITS))


def build_dataset(labels_path: Path, analyte_col: str,
                  targets: pd.DataFrame, strains: pd.DataFrame):
    """(bacdive_id, accession, analyte, label) for the chosen traits only."""
    labels = pd.read_parquet(labels_path)
    labels["analyte_norm"] = labels[analyte_col].map(normalise_name)
    labels = labels[labels["analyte_norm"].isin(targets["analyte_norm"])]

    with_genome = strains.loc[strains["n_genomes"] > 0,
                              ["bacdive_id", "accession", "genus", "family",
                               "species", "is_type_strain", "assembly_level",
                               "genome_score"]]
    df = labels.merge(with_genome, on="bacdive_id", how="inner")
    return df[["bacdive_id", "accession", "genus", "family", "species",
               "is_type_strain", "assembly_level", "genome_score",
               "analyte_norm", "label", "n_obs"]]


def main():
    strains = pd.read_parquet(OUT / "strain_summary.parquet")

    met_targets = select(OUT / "trait_metabolite.csv", "metabolite")
    abx_targets = select(OUT / "trait_antibiotic.csv", "antibiotic")
    met_targets.to_csv(OUT / "targets_metabolite.csv", index=False)
    abx_targets.to_csv(OUT / "targets_antibiotic.csv", index=False)

    print(f"metabolite targets  {len(met_targets)}")
    print(met_targets[["analyte_norm", "n", "n_pos", "n_neg",
                       "minority_frac", "n_genera"]]
          .to_string(index=False, float_format="%.2f"))
    print(f"\nantibiotic targets  {len(abx_targets)}")
    print(abx_targets[["analyte_norm", "n", "n_pos", "n_neg",
                       "minority_frac", "n_genera"]]
          .to_string(index=False, float_format="%.2f"))

    met = build_dataset(OUT / "labels_metabolite.parquet", "metabolite",
                        met_targets, strains)
    abx = build_dataset(OUT / "labels_antibiotic.parquet", "antibiotic",
                        abx_targets, strains)
    met.to_parquet(OUT / "dataset_metabolite.parquet")
    abx.to_parquet(OUT / "dataset_antibiotic.parquet")

    accessions = sorted(set(met["accession"]) | set(abx["accession"]))
    # newline="\n" keeps Unix line endings on Windows too; otherwise each line
    # ends in "\r\n" and download tools may read accessions as "GCA_...\r".
    (OUT / "accessions.txt").write_text("\n".join(accessions) + "\n",
                                        newline="\n")

    print(f"\nmetabolite rows     {len(met):,}  "
          f"strains {met['bacdive_id'].nunique():,}")
    print(f"antibiotic rows     {len(abx):,}  "
          f"strains {abx['bacdive_id'].nunique():,}")
    print(f"genomes to download {len(accessions):,}")
    print(f"  assembly levels: "
          f"{met['assembly_level'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
