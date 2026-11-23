"""Assign every AMR strain to a cross-validation fold, once, for all models.

    python src/08_splits.py

Writes results/splits_amr.csv (committed, so the splits never change
silently): bacdive_id, accession, phylum, class, order, family, genus,
has_genome, fold_random, fold_genus, fold_family. Ranks come from the raw
BacDive records, cleaned by clean_ranks() (synonyms unified, unplaced
strains filled from their genus); the higher ranks feed the taxonomy
baseline.

Three schemes, 5 folds each, assigned per strain so that every drug, and
the pooled models, use the same test strains:
- random:  strains shuffled into folds. Relatives of a test strain are
           usually in training, so this is the optimistic number.
- genus:   whole genera held out; a test strain has no same-genus strain
           in training.
- family:  whole families held out; the hardest, most honest test.

Grouped folds are balanced greedily: groups go largest first (ties in
random order) into whichever fold currently has the fewest strains.
Fixed seed, so the output is identical on every run and machine.

Known limitation: groups follow BacDive's taxonomy as recorded, so
lineages split across genus names (e.g. Escherichia / Shigella) can still
leak across a genus split; the family split covers that case.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bacdive_io as bio  # noqa: E402

N_FOLDS = 5
SEED = 0
RANKS = ["phylum", "class", "order", "family", "genus"]

# BacDive mixes pre- and post-2021 phylum names, and a few class spellings.
# Map each to the name most strains here use, so one lineage is one group.
SYNONYMS = {
    "phylum": {"Pseudomonadota": "Proteobacteria", "Bacillota": "Firmicutes",
               "Bacteroidota": "Bacteroidetes", "Actinomycetota": "Actinobacteria",
               "Planctomycetota": "Planctomycetes", "Spirochaetota": "Spirochaetes",
               "Balneolota": "Balneolaeota"},
    "class": {"Spirochaetes": "Spirochaetia", "Planctomycetacia": "Planctomycetia"},
}
# Genera with no fully placed strain anywhere in BacDive. Placement from
# LPSN, written with the names the rest of this dataset uses.
MANUAL = {
    "Aliarcobacter": ("Proteobacteria", "Epsilonproteobacteria",
                      "Campylobacterales", "Arcobacteraceae"),
}


def clean_ranks(ids: set[int]) -> pd.DataFrame:
    """bacdive_id -> phylum, class, order, family, genus, one placement per genus.

    BacDive records the placement per strain, and after reclassifications
    strains of one genus can sit in different families (e.g. Bradyrhizobium
    in Bradyrhizobiaceae and Nitrobacteraceae), or be "Not assigned". A
    family split would then put one genus on both sides. So every genus gets
    a single placement: the most common fully assigned one among all BacDive
    strains of that genus (after unifying synonyms), else MANUAL.
    """
    def fix(t):
        out = {r: SYNONYMS.get(r, {}).get(t[r], t[r]) for r in RANKS}
        return {r: (None if not v or "not assigned" in v.lower() else v)
                for r, v in out.items()}

    genus_of, full, partial = {}, {}, {}
    for rec in bio.load_records("data/raw_strains.jsonl"):
        t = fix(bio.get_taxonomy(rec))
        key = tuple(t[r] for r in RANKS[:-1])
        target = full if all(key) else partial
        target.setdefault(t["genus"], Counter())[key] += 1
        if bio.get_id(rec) in ids:
            genus_of[bio.get_id(rec)] = t["genus"]

    def place_of(g):
        if g in full:
            return full[g].most_common(1)[0][0]
        if g in MANUAL:
            return MANUAL[g]
        # best partial placement: most ranks known, then most common;
        # unknown ranks become a group of this genus alone
        best = max(partial[g].items(),
                   key=lambda kv: (sum(v is not None for v in kv[0]), kv[1]))[0]
        place = tuple(v or f"{g} (unplaced {r})" for v, r in zip(best, RANKS))
        print(f"  genus {g}: only partly placed in BacDive -> {' > '.join(place)}")
        return place

    places = {g: place_of(g) for g in sorted(set(genus_of.values()))}
    rows = {sid: dict(zip(RANKS, (*places[g], g))) for sid, g in genus_of.items()}
    return pd.DataFrame.from_dict(rows, orient="index")[RANKS]


def grouped_folds(groups: pd.Series, n_folds: int, rng) -> pd.Series:
    sizes = groups.value_counts()
    order = rng.permutation(len(sizes))                 # random tie-break
    ranked = sorted(zip(sizes.index, sizes.values, order),
                    key=lambda t: (-t[1], t[2]))
    load = np.zeros(n_folds, dtype=int)
    fold_of = {}
    for name, size, _ in ranked:
        f = int(np.argmin(load))
        fold_of[name] = f
        load[f] += size
    return groups.map(fold_of)


def main():
    d = pd.read_parquet("data/dataset_antibiotic_pooled.parquet")
    s = (d.drop_duplicates("bacdive_id")
          .sort_values("bacdive_id")[["bacdive_id", "accession"]]
          .reset_index(drop=True))
    s[RANKS] = clean_ranks(set(s["bacdive_id"])).loc[s["bacdive_id"]].to_numpy()

    m = np.load("data/pfam_matrix.npz")
    s["has_genome"] = s["accession"].isin(set(m["accession"]))

    rng = np.random.default_rng(SEED)
    s["fold_random"] = rng.permutation(np.arange(len(s)) % N_FOLDS)
    s["fold_genus"] = grouped_folds(s["genus"], N_FOLDS, rng)
    s["fold_family"] = grouped_folds(s["family"], N_FOLDS, rng)

    # no group may span folds; in the family split, no genus either
    for col, g in [("fold_genus", "genus"), ("fold_family", "family"),
                   ("fold_family", "genus")]:
        assert s.groupby(g)[col].nunique().max() == 1, (col, g)
    for r in RANKS[:-1]:                        # one placement per genus
        assert s.groupby("genus")[r].nunique().max() == 1, r

    out = Path("results/splits_amr.csv")
    s.to_csv(out, index=False, lineterminator="\n")
    print(f"{len(s):,} strains ({(~s.has_genome).sum()} without genome) "
          f"| {s.genus.nunique()} genera | {s.family.nunique()} families")

    labels = pd.read_parquet("data/dataset_antibiotic.parquet")
    for col in ["fold_random", "fold_genus", "fold_family"]:
        print(f"\n{col}: strains per fold {s[col].value_counts().sort_index().tolist()}")
        x = labels.merge(s[["bacdive_id", col]], on="bacdive_id")
        t = x.groupby(["analyte_norm", col]).label.agg(
            lambda v: f"{v.sum()}/{len(v)}").unstack()
        t.index = [i[:15] for i in t.index]
        print("  resistant/total per fold:\n" + t.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
