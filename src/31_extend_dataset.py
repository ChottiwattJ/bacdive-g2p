"""Fold the genomes found by 28 into a second, larger copy of the dataset.

    python src/31_extend_dataset.py           (g2p env; after 06 on the
                                               data/genomes_extra manifest)

28 found genomes for strains BacDive links none to, and 05/06 downloaded
and scanned them. This builds an *_ext copy of every table the models
need, so the larger dataset can be compared with the current one instead
of silently replacing it. Nothing already committed is overwritten.

    data/genomes_all/manifest.csv          both manifests, bacdive_id filled
    data/dataset_antibiotic_ext.parquet    + the new strains (8 drugs)
    data/dataset_antibiotic_ext_pooled.parquet
    results/splits_amr_ext.csv             bacdive_id, accession, ranks
    data/pfam_ext_matrix.npz               via 07
    data/gtdb_distance_ext.npz             via 20
    results/splits_gtdb_ext.csv            via 21

Then the comparison is the same network on each:

    python src/16_multitask_nn.py --features pfam --splits-file \
        results/splits_gtdb.csv --splits fold_d005 fold_d015 fold_d025 \
        fold_d040 --tag _gtdb --all-drugs 30
    python src/16_multitask_nn.py --features pfam_ext --labels \
        data/dataset_antibiotic_ext.parquet --splits-file \
        results/splits_gtdb_ext.csv --splits fold_d005 fold_d015 \
        fold_d025 fold_d040 --tag _gtdbext --all-drugs 30
"""

from __future__ import annotations

import csv
import importlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sel = importlib.import_module("04_select_targets")

PY = [sys.executable]


def run(cmd):
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def main():
    found = pd.read_csv("data/found_genomes.csv")
    extra = pd.read_csv("data/genomes_extra/manifest.csv")
    extra = extra[extra.status.isin(["ok", "fallback"])]
    # 05 could not fill bacdive_id for these (they are not in strain_summary)
    id_of = dict(zip(found.gca, found.bacdive_id))
    extra["bacdive_id"] = extra.requested.map(id_of)
    missing = extra.bacdive_id.isna().sum()
    extra = extra[extra.bacdive_id.notna()].copy()
    extra["bacdive_id"] = extra.bacdive_id.astype(int)
    print(f"{len(extra):,} new genomes with a strain ({missing} unmatched)")

    base = pd.read_csv("data/genomes/manifest.csv")
    # One accession must carry exactly one strain: the Pfam matrix is keyed by
    # accession, so two strains on one genome would be identical feature rows
    # (and 21's merge on accession would duplicate both). A few of 28's hits are
    # assemblies BacDive already links to a different strain, or to each other.
    extra["acc"] = extra.used.str.split(".").str[0]
    taken = set(base.used.str.split(".").str[0])
    clash = extra[extra.acc.isin(taken)]
    extra = extra[~extra.acc.isin(taken)]
    dup = extra[extra.duplicated("acc", keep=False)]
    extra = extra.drop_duplicates("acc").drop(columns="acc").copy()
    print(f"  dropped {len(clash)} already in the dataset under another strain"
          f"{' (' + ', '.join(clash.acc) + ')' if len(clash) else ''}"
          f" and {len(dup) - dup.acc.nunique() if len(dup) else 0} sharing a genome "
          f"with another new strain -> {len(extra):,} kept")
    allman = Path("data/genomes_all")
    allman.mkdir(exist_ok=True)
    pd.concat([base, extra[base.columns]], ignore_index=True).to_csv(
        allman / "manifest.csv", index=False, lineterminator="\n")

    # ---- label tables ----
    st = pd.read_parquet("data/strain_summary.parquet").set_index("bacdive_id")
    raw = pd.read_parquet("data/labels_antibiotic.parquet")
    raw["analyte_norm"] = raw.antibiotic.map(sel.normalise_name)
    raw = (raw.groupby(["bacdive_id", "analyte_norm"])
           .agg(label=("label", "first"), n=("label", "nunique"),
                n_obs=("n_obs", "sum")).reset_index())
    raw = raw[raw.n == 1].drop(columns="n")           # drop conflicts, as 04 does
    acc_of = dict(zip(extra.bacdive_id, extra.used.str.split(".").str[0]))
    gen_of = dict(zip(extra.bacdive_id, extra.used))
    new = raw[raw.bacdive_id.isin(acc_of)].copy()
    for col in ["genus", "family", "species", "is_type_strain",
                "assembly_level", "genome_score"]:
        new[col] = new.bacdive_id.map(st[col])
    new["accession"] = new.bacdive_id.map(acc_of)

    for suffix, src in [("", "data/dataset_antibiotic.parquet"),
                        ("_pooled", "data/dataset_antibiotic_pooled.parquet")]:
        old = pd.read_parquet(src)
        keep = (new[new.analyte_norm.isin(set(old.analyte_norm))] if suffix == ""
                else new)
        add = keep[[c for c in old.columns if c in keep.columns]].copy()
        for c in old.columns:
            if c not in add.columns:
                add[c] = pd.NA
        out = pd.concat([old, add[old.columns]], ignore_index=True)
        out = out.drop_duplicates(["bacdive_id", "analyte_norm"])
        p = f"data/dataset_antibiotic_ext{suffix}.parquet"
        out.to_parquet(p, index=False)
        print(f"  {p}: {len(old):,} -> {len(out):,} rows, "
              f"{out.bacdive_id.nunique():,} strains")

    # ---- taxonomy table for 21 ----
    ranks = ["phylum", "class", "order", "family", "genus"]
    old_tax = pd.read_csv("results/splits_amr.csv")[["bacdive_id", "accession", *ranks]]
    ext = pd.read_parquet("data/dataset_antibiotic_ext.parquet")
    tax_new = (ext[~ext.bacdive_id.isin(set(old_tax.bacdive_id))]
               .drop_duplicates("bacdive_id")[["bacdive_id", "accession", "genus",
                                               "family"]])
    # phylum/class/order are not in the label table; take them from the strains
    # that share the family, which is how the GTDB ranks are used downstream
    fam_map = old_tax.drop_duplicates("family").set_index("family")
    for r in ["phylum", "class", "order"]:
        tax_new[r] = tax_new.family.map(fam_map[r])
    tax = pd.concat([old_tax, tax_new[old_tax.columns]], ignore_index=True)
    tax.to_csv("results/splits_amr_ext.csv", index=False, lineterminator="\n")
    print(f"  results/splits_amr_ext.csv: {len(tax):,} strains "
          f"({tax_new[['phylum']].isna().sum().iloc[0]} with no phylum)")

    # ---- matrix, distances, splits ----
    Path("data/ext").mkdir(exist_ok=True)
    run([*PY, "src/07_pfam_matrix.py", "--genomes", "data/genomes_all",
         "--out", "data/ext"])
    Path("data/pfam_ext_matrix.npz").write_bytes(
        Path("data/ext/pfam_matrix.npz").read_bytes())
    run([*PY, "src/20_gtdb_distance.py", "--matrix", "data/pfam_ext_matrix.npz",
         "--out", "data/gtdb_distance_ext.npz"])
    run([*PY, "src/21_gtdb_splits.py", "--distance", "data/gtdb_distance_ext.npz",
         "--taxonomy", "results/splits_amr_ext.csv",
         "--labels", "data/dataset_antibiotic_ext.parquet",
         "--out", "results/splits_gtdb_ext.csv"])
    print("\ndone - now run 16 on --features pfam_ext with "
          "--labels data/dataset_antibiotic_ext.parquet and "
          "--splits-file results/splits_gtdb_ext.csv")


if __name__ == "__main__":
    main()
