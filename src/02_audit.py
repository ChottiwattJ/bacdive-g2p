"""Smoke test + first data audit.

Run from the project root:
    python src/02_audit.py
"""

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bacdive_io as bio

RAW = Path("data/raw_strains.jsonl")

# --- 1. fetch a small slice first; widen once this looks right ---
bio.fetch_range(1, 500, RAW)

# --- 2. flatten into one row per strain ---
rows = []
for rec in bio.load_records(RAW):
    tax = bio.get_taxonomy(rec)
    rows.append({
        "bacdive_id": bio.get_id(rec),
        **tax,
        "n_accessions": len(bio.get_genome_accessions(rec)),
        "n_metabolite": len(bio.get_metabolite_utilization(rec)),
        "n_resistance": len(bio.get_antibiotic_resistance(rec)),
        "n_antibiogram": len(bio.get_antibiogram(rec)),
        "n_api": len(bio.get_api_tests(rec)),
    })

df = pd.DataFrame(rows)
df.to_parquet("data/strain_summary.parquet")

# --- 3. coverage ---
has_genome = df["n_accessions"] > 0
print(f"strains fetched        {len(df)}")
print(f"with genome accession  {has_genome.sum()}")
print(f"type strains           {df['is_type_strain'].sum()}")
print()
for col, label in [("n_metabolite", "metabolite utilization"),
                   ("n_api", "API tests"),
                   ("n_resistance", "antibiotic resistance"),
                   ("n_antibiogram", "antibiogram")]:
    both = ((df[col] > 0) & has_genome).sum()
    print(f"{label:<24} any {(df[col] > 0).sum():>5}   with genome {both:>5}")

# --- 4. per-trait counts: the table that decides what is modellable ---
counts = Counter()
labels = {}
for rec in bio.load_records(RAW):
    if not bio.get_genome_accessions(rec):
        continue
    for row in bio.get_metabolite_utilization(rec):
        name, result = row["metabolite"], row["utilization"]
        if name and result:
            counts[name] += 1
            labels.setdefault(name, Counter())[result] += 1

trait = pd.DataFrame([
    {"metabolite": name,
     "n": n,
     "n_pos": labels[name].get("+", 0),
     "n_neg": labels[name].get("-", 0)}
    for name, n in counts.most_common()
])
if not trait.empty:
    trait["minority_frac"] = (
        trait[["n_pos", "n_neg"]].min(axis=1) / trait[["n_pos", "n_neg"]].sum(axis=1)
    )
    trait.to_csv("data/metabolite_trait_counts.csv", index=False)
    print()
    print(trait.head(25).to_string(index=False))
