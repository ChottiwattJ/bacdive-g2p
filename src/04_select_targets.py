"""Pick target traits and emit the genome accession list to download.

    python src/04_select_targets.py

Reads the audit outputs, applies the selection rules, and writes:
    data/targets_metabolite.csv   chosen compounds
    data/targets_antibiotic.csv   chosen antibiotics (per-drug models)
    data/dataset_metabolite.parquet         labels for the chosen compounds
    data/dataset_antibiotic.parquet         labels for the chosen antibiotics
    data/dataset_antibiotic_pooled.parquet  ALL antibiotic labels of genome
                                            strains, for the pooling ladder
    data/accessions_amr.txt       genomes of the AMR arm (download these first)
    data/accessions.txt           all genomes needed, one INSDC accession per line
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

# Antibiotics get a lower strain minimum (decided 2026-11-22). At 800 only
# O/129 passes; at 500 seven real drugs do, at the cost of wider error bars,
# which must be reported. Pooling across drugs is analysed alongside.
MIN_STRAINS_ABX = 500

# Drug class and molecular target for the pooling ladder
# (single drug -> same class -> same target -> all drugs).
DRUG_CLASS = {
    "kanamycin":       ("aminoglycoside", "ribosome 30S"),
    "gentamicin":      ("aminoglycoside", "ribosome 30S"),
    "streptomycin":    ("aminoglycoside", "ribosome 30S"),
    "tetracycline":    ("tetracycline",   "ribosome 30S"),
    "chloramphenicol": ("amphenicol",     "ribosome 50S"),
    "erythromycin":    ("macrolide",      "ribosome 50S"),
    "ampicillin":      ("beta-lactam",    "cell wall (PBP)"),
}


def normalise_name(name: str) -> str:
    """Case-fold and strip. Does NOT merge stereoisomers or near-synonyms.

    'Lincomycin' -> 'lincomycin' is safe. 'glucose' vs 'D-glucose' is left
    alone: whether those are the same assay is a biological judgement, not a
    string operation, and merging them silently would hide it.
    """
    return name.strip().lower()


def select(trait_csv: Path, analyte_col: str,
           min_strains: int = MIN_STRAINS) -> pd.DataFrame:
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

    keep = merged[(merged["n"] >= min_strains) &
                  (merged["minority_frac"] >= MIN_MINORITY) &
                  (merged["n_genera"] >= MIN_GENERA)]
    # Tie-break on the name: without it, a tie at the MAX_TRAITS cutoff would
    # let the sort algorithm, not a rule, decide which compound is selected.
    return (keep.sort_values(["n", "analyte_norm"], ascending=[False, True])
                .head(MAX_TRAITS))


def collapse_case_variants(labels: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One row per (strain, analyte_norm) after case-folding.

    'Lincomycin' and 'lincomycin' for the same strain become one row. Same
    rule as the audit: keep the label if all rows agree (n_obs summed),
    drop the pair if they disagree. Returns (labels, n_conflicts_dropped).
    """
    g = (labels.groupby(["bacdive_id", "analyte_norm"])
               .agg(label=("label", "first"), n_labels=("label", "nunique"),
                    n_obs=("n_obs", "sum"))
               .reset_index())
    conflicts = int((g["n_labels"] > 1).sum())
    return g[g["n_labels"] == 1].drop(columns="n_labels"), conflicts


def build_dataset(labels_path: Path, analyte_col: str,
                  targets: pd.DataFrame | None, strains: pd.DataFrame):
    """(bacdive_id, accession, analyte, label) for genome strains.

    targets=None keeps every analyte (the pooled antibiotic dataset).
    """
    labels = pd.read_parquet(labels_path)
    labels["analyte_norm"] = labels[analyte_col].map(normalise_name)
    if targets is not None:
        labels = labels[labels["analyte_norm"].isin(targets["analyte_norm"])]
    labels, conflicts = collapse_case_variants(labels)
    if conflicts:
        print(f"  {labels_path.name}: dropped {conflicts} case-variant "
              f"conflicts")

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
    abx_targets = select(OUT / "trait_antibiotic.csv", "antibiotic",
                         min_strains=MIN_STRAINS_ABX)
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
    pooled = build_dataset(OUT / "labels_antibiotic.parquet", "antibiotic",
                           None, strains)
    drug = pooled["analyte_norm"].map(DRUG_CLASS)
    pooled["drug_class"] = drug.str[0]      # None outside the seven drugs
    pooled["drug_target"] = drug.str[1]
    met.to_parquet(OUT / "dataset_metabolite.parquet")
    abx.to_parquet(OUT / "dataset_antibiotic.parquet")
    pooled.to_parquet(OUT / "dataset_antibiotic_pooled.parquet")

    # newline="\n" keeps Unix line endings on Windows too; otherwise each line
    # ends in "\r\n" and download tools may read accessions as "GCA_...\r".
    amr_acc = sorted(set(pooled["accession"]))
    accessions = sorted(set(met["accession"]) | set(amr_acc))
    (OUT / "accessions_amr.txt").write_text("\n".join(amr_acc) + "\n",
                                            newline="\n")
    (OUT / "accessions.txt").write_text("\n".join(accessions) + "\n",
                                        newline="\n")

    print(f"\nmetabolite rows     {len(met):,}  "
          f"strains {met['bacdive_id'].nunique():,}")
    print(f"antibiotic rows     {len(abx):,}  "
          f"strains {abx['bacdive_id'].nunique():,}  (per-drug targets)")
    print(f"antibiotic pooled   {len(pooled):,}  "
          f"strains {pooled['bacdive_id'].nunique():,}  "
          f"drugs {pooled['analyte_norm'].nunique():,}")
    print(f"genomes to download {len(accessions):,}  "
          f"(AMR arm {len(amr_acc):,})")
    print(f"  assembly levels: "
          f"{met['assembly_level'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
