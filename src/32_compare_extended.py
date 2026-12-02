"""Did the 85 extra genomes change anything?

    python src/32_compare_extended.py        (g2p env; after 31 and the two
                                              16 runs it prints)

Compares the same network on the current dataset and on the extended one
(85 strains and ~146 labels on the 8 drugs more), on each dataset's own
GTDB distance splits. The splits are rebuilt for the extended set, so the
two runs are not on identical test genomes - this answers "is the larger
dataset better", not "are these 85 genomes easy".

Writes results/extended_comparison.csv.
"""

from __future__ import annotations

import pandas as pd

A = "results/baseline_mtl_all_pfam_amr_all30_gtdb.csv"
B = "results/baseline_mtl_all_pfam_ext_amr_all30_gtdbext.csv"


def main():
    a = pd.read_csv(A)
    b = pd.read_csv(B)
    t = pd.DataFrame({
        "current": a.groupby("split").mcc.mean(),
        "extended": b.groupby("split").mcc.mean(),
    })
    t["diff"] = t.extended - t.current
    t.index = [{"d005": "t > 0.05", "d015": "t > 0.15", "d025": "t > 0.25",
                "d040": "t > 0.40"}.get(i, i) for i in t.index]
    print("mean MCC over the 8 drugs\n")
    print(t.round(3).to_string())

    n = pd.DataFrame({"current": a.groupby("split").n.sum(),
                      "extended": b.groupby("split").n.sum()})
    print("\ntest predictions scored:")
    print(n.to_string())

    per = (a.merge(b, on=["drug", "split"], suffixes=("_cur", "_ext"))
           .assign(diff=lambda d: d.mcc_ext - d.mcc_cur))
    print("\nper drug, mean over the four splits:")
    g = per.groupby("drug")[["mcc_cur", "mcc_ext", "diff"]].mean()
    g.index = [d[:15] for d in g.index]
    print(g.round(3).to_string())
    t.round(4).to_csv("results/extended_comparison.csv", lineterminator="\n")
    print("\nwrote results/extended_comparison.csv")


if __name__ == "__main__":
    main()
