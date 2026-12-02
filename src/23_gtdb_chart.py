"""Chart of 22's result: MCC as the test set gets further from training.

    python src/23_gtdb_chart.py      -> results/gtdb_eval_chart.html

Standalone HTML with an inline SVG (no plotting library needed): one line
per model, 95% cluster-bootstrap bands for the network and the best
taxonomy reference, direct labels, hover tooltips on every point, light
and dark themes, and the numbers in a table underneath. Palette: the
validated default categorical slots 1-4 (blue, orange, aqua, yellow).
"""

from __future__ import annotations

import html

import pandas as pd

SERIES = [  # model, label, light, dark, band?
    ("network", "Pfam network", "#257de0", "#338ced", True),
    ("best_tax", "Best taxonomy reference", "#f47230", "#e76624", True),
    ("attn", "ESM-2 attention network", "#00b894", "#00a888", False),
]
TABLE_ONLY = [  # rows in the table, no line (crossing lines: 3 hues is the all-pairs colour-blind cap)
    ("esm_network", "ESM-2 clusters network"),
    ("pfam_esm", "Pfam + ESM-2 networks (average)"),
    ("pfam_logreg", "Pfam logistic regression"),
    ("tree_knn", "Nearest relatives on GTDB tree"),
    ("network_minus_best_tax", "Pfam network − best taxonomy"),
    ("attn_minus_best_tax", "Attention − best taxonomy"),
    ("pfam_esm_minus_best_tax", "Pfam + ESM-2 − best taxonomy"),
]
XLAB = {"d005": ["t > 0.05", "≈ genus"], "d015": ["t > 0.15", "≈ family"],
        "d025": ["t > 0.25", ""], "d040": ["t > 0.40", "≈ beyond order"]}
W, H = 880, 440
L, R, TOP, BOT = 64, 230, 24, 64
YMAX = 0.5


def main():
    s = pd.read_csv("results/gtdb_eval.csv")
    splits = list(XLAB)
    xs = {sp: L + i * (W - L - R) / (len(splits) - 1) for i, sp in enumerate(splits)}

    def y(v):
        return TOP + (1 - v / YMAX) * (H - TOP - BOT)

    def val(model, sp, col="mcc"):
        return float(s[(s.model == model) & (s.split == sp)][col].iloc[0])

    parts = []
    for g in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:          # recessive grid
        parts.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}"/>'
                     f'<text class="tick" x="{L - 10}" y="{y(g) + 4:.1f}" text-anchor="end">{g:.1f}</text>')
    for sp in splits:
        a, b = XLAB[sp]
        parts.append(f'<text class="tick" x="{xs[sp]:.1f}" y="{H - BOT + 22}" text-anchor="middle">{a}</text>'
                     f'<text class="tick2" x="{xs[sp]:.1f}" y="{H - BOT + 40}" text-anchor="middle">{b}</text>')
    parts.append(f'<text class="axis" transform="translate(16,{(TOP + H - BOT) / 2:.0f}) rotate(-90)" '
                 f'text-anchor="middle">Mean MCC over 8 drugs</text>')
    for i, (m, _, _, _, band) in enumerate(SERIES):  # bands first, under the lines
        if band:
            up = " ".join(f"{xs[sp]:.1f},{y(val(m, sp, 'hi')):.1f}" for sp in splits)
            dn = " ".join(f"{xs[sp]:.1f},{y(val(m, sp, 'lo')):.1f}" for sp in reversed(splits))
            parts.append(f'<polygon class="band s{i}" points="{up} {dn}"/>')
    for i, (m, label, _, _, _) in enumerate(SERIES):
        pts = " ".join(f"{xs[sp]:.1f},{y(val(m, sp)):.1f}" for sp in splits)
        parts.append(f'<polyline class="line s{i}" points="{pts}"/>')
    for i, (m, label, _, _, _) in enumerate(SERIES):
        for sp in splits:
            v, lo, hi = val(m, sp), val(m, sp, "lo"), val(m, sp, "hi")
            tip = html.escape(f"{label}, {XLAB[sp][0]}: MCC {v:.2f} (95% {lo:.2f}–{hi:.2f})")
            parts.append(f'<g class="pt"><circle class="hit" cx="{xs[sp]:.1f}" cy="{y(v):.1f}" r="12"/>'
                         f'<circle class="dot s{i}" cx="{xs[sp]:.1f}" cy="{y(v):.1f}" r="5"/>'
                         f'<title>{tip}</title></g>')
    # direct labels at the right end, nudged apart so they never collide
    ends = sorted(((y(val(m, splits[-1])), i, label)
                   for i, (m, label, _, _, _) in enumerate(SERIES)), key=lambda t: t[0])
    placed = []
    for yy, i, label in ends:
        yy = max(yy, placed[-1] + 18) if placed else yy
        placed.append(yy)
        parts.append(f'<text class="dlabel" x="{W - R + 14}" y="{yy + 4:.1f}">{html.escape(label)}</text>')

    legend = "".join(f'<span class="key"><i class="sw s{i}"></i>{html.escape(lab)}</span>'
                     for i, (_, lab, _, _, _) in enumerate(SERIES))
    rows = []
    for m, label in [(m, lab) for m, lab, *_ in SERIES] + TABLE_ONLY:
        cells = "".join(
            f"<td>{val(m, sp):+.2f} [{val(m, sp, 'lo'):+.2f}, {val(m, sp, 'hi'):+.2f}]</td>"
            if m.endswith("_minus_best_tax") else
            f"<td>{val(m, sp):.2f} [{val(m, sp, 'lo'):.2f}, {val(m, sp, 'hi'):.2f}]</td>"
            for sp in splits)
        rows.append(f"<tr><th scope='row'>{html.escape(label)}</th>{cells}</tr>")
    head = "".join(f"<th scope='col'>{XLAB[sp][0]}</th>" for sp in splits)

    css_series = "\n".join(
        f".s{i}{{--c:{light}}} :root[data-theme=dark] .s{i}{{--c:{dark}}}"
        f"@media (prefers-color-scheme:dark){{:root:not([data-theme=light]) .s{i}{{--c:{dark}}}}}"
        for i, (_, _, light, dark, _) in enumerate(SERIES))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GTDB Distance Splits</title>
<style>
:root {{ --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e6e6e6; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme=light]) {{ --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#333333; }} }}
:root[data-theme=dark] {{ --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#333333; }}
body {{ background:var(--surface); color:var(--ink); font:15px/1.45 system-ui, sans-serif; margin:0; padding:24px 16px; }}
main {{ max-width:{W}px; margin:0 auto; }}
h1 {{ font-size:20px; margin:0 0 4px; }} p {{ margin:0 0 12px; color:var(--ink2); }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 18px; margin:8px 0 4px; font-size:13px; }}
.key {{ display:inline-flex; align-items:center; gap:6px; }}
.sw {{ width:14px; height:3px; border-radius:2px; background:var(--c); display:inline-block; }}
svg {{ width:100%; height:auto; display:block; }}
.grid {{ stroke:var(--grid); stroke-width:1; }}
.tick {{ fill:var(--ink2); font-size:12px; }} .tick2 {{ fill:var(--ink2); font-size:11px; }}
.axis {{ fill:var(--ink2); font-size:12px; }}
.band {{ fill:var(--c); opacity:.14; }}
.line {{ fill:none; stroke:var(--c); stroke-width:2; stroke-linejoin:round; }}
.dot {{ fill:var(--c); stroke:var(--surface); stroke-width:2; }}
.hit {{ fill:transparent; }} .pt:hover .dot {{ r:7; }}
.dlabel {{ fill:var(--ink); font-size:13px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; margin-top:16px; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--grid); font-variant-numeric:tabular-nums; }}
.scroll {{ overflow-x:auto; }}
{css_series}
</style></head>
<body><main>
<h1>Genome models vs relatedness, as test genomes get further from training</h1>
<p>Every test genome is more than t from every training genome on the GTDB tree. Shaded: 95% cluster-bootstrap interval. Hover a point for its value.</p>
<div class="legend">{legend}</div>
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Line chart of mean MCC at four distance thresholds for three models; values in the table below">
{''.join(parts)}
</svg>
<div class="scroll"><table><caption style="text-align:left;color:var(--ink2);padding-bottom:4px">Mean MCC over the 8 drugs [95% interval]</caption>
<thead><tr><th scope="col">Model</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</main></body></html>
"""
    with open("results/gtdb_eval_chart.html", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    print("wrote results/gtdb_eval_chart.html")


if __name__ == "__main__":
    main()
