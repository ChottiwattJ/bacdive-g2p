"""Phylogenetic distance between our genomes, from the GTDB reference tree.

    python src/20_gtdb_distance.py

For the PI's suggestion (2026-12-01): split train/test by a quantitative
genome distance instead of by named taxonomic ranks. GTDB's tree is built
from 120 conserved marker proteins (53 for archaea), so its branch lengths
measure ancestry at every depth, from species to phylum, unlike ANI or
Mash, which saturate beyond genus.

Input (GTDB release in data/gtdb/VERSION.txt; downloaded from
data.gtdb.ecogenomic.org/releases/latest/, MD5s checked):
- bac120.tree.gz, ar53.tree.gz         one leaf per species representative
- bac120_taxonomy.tsv.gz, ar53_taxonomy.tsv.gz   every GTDB genome -> taxonomy

Method
- Each of our genomes is looked up in GTDB by its assembly number, ignoring
  GCA/GCF and version (GTDB lists a genome under RefSeq GCF when it has one).
- Its GTDB species points to that species' representative leaf in the tree.
  Two of our genomes in the same GTDB species are at distance 0; otherwise
  the distance is the patristic distance (sum of branch lengths along the
  tree path) between their representatives.
- Bacteria and archaea are in different trees: their distance is infinite.
- Genomes not in GTDB (e.g. failed its quality filters, or newer than the
  release) are listed and get no distance (NaN rows).

Writes data/gtdb_distance.npz:
- D           float32 genomes x genomes patristic distance (inf across domains,
              NaN for unmapped genomes); same row order as data/pfam_matrix.npz
- accession   row labels (as in pfam_matrix.npz)
- gtdb_taxonomy, gtdb_species, gtdb_leaf   per genome ('' if unmapped)
and prints coverage and how distances line up with GTDB ranks.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

GT = Path("data/gtdb")
TOKEN = re.compile(r"'(?:[^']|'')*'|[(),;:]|[^(),;:']+")


def number(acc: str) -> str:
    """'RS_GCF_000005845.2' / 'GCA_000005845' -> '000005845'."""
    m = re.search(r"GC[AF]_(\d+)", acc)
    return m.group(1) if m else ""


def parse_newick(text: str):
    """-> parent, branch length, label arrays (node 0 is the root)."""
    parent, blen, label = [-1], [0.0], [""]
    cur, after_colon = 0, False
    for tok in TOKEN.findall(text):
        if tok == "(":
            parent.append(cur); blen.append(0.0); label.append("")
            cur = len(parent) - 1
        elif tok == ",":
            parent.append(parent[cur]); blen.append(0.0); label.append("")
            cur = len(parent) - 1
        elif tok == ")":
            cur = parent[cur]
        elif tok == ":":
            after_colon = True
            continue
        elif tok == ";":
            break
        elif after_colon:
            blen[cur] = float(tok)
        else:
            label[cur] = tok.strip("'").replace("''", "'")
        after_colon = False
    return np.array(parent), np.array(blen), label


def pairwise(parent, blen, label, wanted: list[str]) -> np.ndarray:
    """Patristic distances between the leaves named in `wanted`."""
    idx = {lab: i for i, lab in enumerate(label) if lab in set(wanted)}
    missing = set(wanted) - idx.keys()
    if missing:
        raise SystemExit(f"{len(missing)} leaves not in tree, e.g. {sorted(missing)[:3]}")
    n = len(wanted)
    pos = {lab: k for k, lab in enumerate(wanted)}
    D = np.zeros((n, n), np.float64)
    # mark the nodes on paths from wanted leaves to the root
    children: dict[int, list[int]] = {}
    for lab, node in idx.items():
        while node > 0:
            p = int(parent[node])
            kids = children.setdefault(p, [])
            if node in kids:
                break
            kids.append(node)
            node = p
    # post-order: each node carries (leaf positions, distance to the node)
    group: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lab, node in idx.items():
        group[node] = (np.array([pos[lab]]), np.array([0.0]))
    order, stack = [], [0]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children.get(v, []))
    for v in reversed(order):
        if v not in children:
            continue
        parts = [(group[c][0], group[c][1] + blen[c]) for c in children[v]]
        if v in group:                                 # a wanted leaf with kids: n/a
            parts.append(group[v])
        for a in range(len(parts)):
            for b in range(a + 1, len(parts)):
                ia, da = parts[a]; ib, db = parts[b]
                d = da[:, None] + db[None, :]
                D[np.ix_(ia, ib)] = d
                D[np.ix_(ib, ia)] = d.T
        group[v] = (np.concatenate([p[0] for p in parts]),
                    np.concatenate([p[1] for p in parts]))
        for c in children[v]:
            group.pop(c, None)
    return D


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="data/pfam_matrix.npz",
                    help="row order and accessions come from here")
    ap.add_argument("--out", default="data/gtdb_distance.npz")
    args = ap.parse_args()
    tax = pd.concat([pd.read_csv(GT / f, sep="\t", header=None, names=["gtdb", "taxonomy"],
                                 dtype=str).assign(domain=dom)
                     for f, dom in [("bac120_taxonomy.tsv.gz", "bac"),
                                    ("ar53_taxonomy.tsv.gz", "arc")]])
    tax["number"] = tax.gtdb.map(number)
    tax["species"] = tax.taxonomy.str.extract(r"s__([^;]*)$")[0]
    # one row per assembly number: prefer RefSeq (RS_), as GTDB does
    tax = tax.sort_values("gtdb", ascending=False).drop_duplicates("number")
    by_number = tax.set_index("number")

    trees = {}
    for dom, f in [("bac", "bac120.tree.gz"), ("arc", "ar53.tree.gz")]:
        with gzip.open(GT / f, "rt") as fh:
            trees[dom] = parse_newick(fh.read())
        leaves = {lab for lab in trees[dom][2] if lab.startswith(("RS_", "GB_"))}
        print(f"{f}: {len(trees[dom][0]):,} nodes, {len(leaves):,} species leaves", flush=True)
    rep_of = {}                                        # species -> representative leaf
    for dom in trees:
        for lab in trees[dom][2]:
            if lab.startswith(("RS_", "GB_")):
                num = number(lab)
                if num in by_number.index:
                    rep_of[by_number.loc[num, "species"]] = (dom, lab)

    m = np.load(args.matrix, allow_pickle=True)
    acc = m["accession"]
    rows = []
    for a in acc:
        num = number(a)
        if num in by_number.index:
            r = by_number.loc[num]
            dom, leaf = rep_of.get(r.species, ("", ""))
            rows.append((r.taxonomy, r.species, dom, leaf))
        else:
            rows.append(("", "", "", ""))
    g = pd.DataFrame(rows, columns=["taxonomy", "species", "domain", "leaf"])
    mapped = g.leaf != ""
    print(f"\n{mapped.sum():,} of {len(g):,} genomes placed in the GTDB tree "
          f"({(~mapped).sum()} not: not in GTDB, or species without a tree leaf); "
          f"{g.loc[mapped, 'leaf'].nunique():,} distinct species leaves", flush=True)

    D = np.full((len(g), len(g)), np.nan, np.float32)
    for dom in ["bac", "arc"]:
        sel = np.flatnonzero(mapped & (g.domain == dom))
        if not len(sel):
            continue
        leaves = sorted(set(g.leaf.iloc[sel]))
        Dl = pairwise(*trees[dom], leaves)
        k = {lab: i for i, lab in enumerate(leaves)}
        li = np.array([k[g.leaf.iloc[s]] for s in sel])
        D[np.ix_(sel, sel)] = Dl[np.ix_(li, li)]
    bac = np.flatnonzero(mapped & (g.domain == "bac"))
    arc = np.flatnonzero(mapped & (g.domain == "arc"))
    D[np.ix_(bac, arc)] = np.inf
    D[np.ix_(arc, bac)] = np.inf
    np.fill_diagonal(D, 0)

    np.savez_compressed(args.out, D=D, accession=acc,
                        gtdb_taxonomy=g.taxonomy.to_numpy(str),
                        gtdb_species=g.species.to_numpy(str),
                        gtdb_leaf=g.leaf.to_numpy(str))
    print(f"wrote {args.out}", flush=True)

    # how do distances line up with GTDB ranks? (bacteria, mapped pairs)
    ranks = ["phylum", "class", "order", "family", "genus", "species"]
    parts = g.taxonomy.str.split(";", expand=True)
    sub = D[np.ix_(bac, bac)]
    iu = np.triu_indices(len(bac), 1)
    dist = sub[iu]
    print("\npatristic distance between two of our genomes, by the deepest GTDB "
          "rank they share (median, 10th-90th pct):")
    shared_any = np.zeros(len(dist), bool)
    for depth in range(len(ranks), 0, -1):
        col = parts.iloc[bac, depth].to_numpy()
        same = (col[iu[0]] == col[iu[1]]) & ~shared_any
        shared_any |= same
        v = dist[same]
        if len(v):
            print(f"  same {ranks[depth - 1]:8s} {len(v):>9,} pairs  {np.median(v):6.3f} "
                  f"({np.quantile(v, .1):.3f}-{np.quantile(v, .9):.3f})")
    v = dist[~shared_any]
    print(f"  different phylum {len(v):>9,} pairs  {np.median(v):6.3f} "
          f"({np.quantile(v, .1):.3f}-{np.quantile(v, .9):.3f})")
    if (~mapped).any():
        print("\nnot placed:", ", ".join(acc[~mapped.to_numpy()][:15]),
              "..." if (~mapped).sum() > 15 else "")


if __name__ == "__main__":
    main()
