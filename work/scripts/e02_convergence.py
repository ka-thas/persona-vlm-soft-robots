"""Convergence of E02 runs per persona: population diversity per generation, one column per term.

Reads the per_generation.csv files that e02_analyze.py writes (one per term) and plots, per condition, the mean over
seeds of the within-population Hamming distance. The grey band is neutral's noise
reference: the range of the condition mean over neutral's three GA replicates (no ga-seed, ga1, ga2).

    .venv/bin/python scripts/e02_convergence.py out/analysis/E02.2_conv/adorably.csv out/analysis/E02.2_conv/naturally.csv \
        --out out/analysis/E02.2_conv/convergence.png
"""

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from e02_analyze import ORDER, RANDOM_COLOR, color  # noqa: E402

# distinct bodies is left out: mutation keeps ~22-25 of 30 distinct in every condition, random included
PANELS = [("hamming", "diversity (mean pairwise Hamming distance, cells of 49)")]


def load(path):
    """{condition: {ga_seed: array[seed, generation]}} for each measure."""
    rows = list(csv.DictReader(open(path)))
    term = rows[0]["term"]
    data = {k: collections.defaultdict(lambda: collections.defaultdict(dict)) for k, _ in PANELS}
    for r in rows:
        for k, _ in PANELS:
            data[k][r["condition"]][r["ga_seed"]][(int(r["seed"]), int(r["generation"]))] = float(r[k])
    out = {}
    for k, _ in PANELS:
        out[k] = {}
        for cond, by_ga in data[k].items():
            out[k][cond] = {}
            for ga, cells in by_ga.items():
                seeds = sorted({s for s, _ in cells})
                gens = sorted({g for _, g in cells})
                out[k][cond][ga] = np.array([[cells[s, g] for g in gens] for s in seeds])
    return term, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    terms = [load(p) for p in args.csvs]
    fig, axes = plt.subplots(len(PANELS), len(terms), figsize=(5.2 * len(terms), 4.6), sharex=True, sharey="row",
                             squeeze=False)
    for col, (term, data) in enumerate(terms):
        for row, (key, title) in enumerate(PANELS):
            ax = axes[row, col]
            conds = sorted(data[key], key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))
            for cond in conds:
                by_ga = data[key][cond]
                main_run = by_ga.get("", next(iter(by_ga.values())))
                g = np.arange(main_run.shape[1])
                if cond == "neutral" and len(by_ga) > 1:
                    means = np.array([a.mean(0) for a in by_ga.values()])
                    ax.fill_between(g, means.min(0), means.max(0), color="#b5b4ae", alpha=0.35, linewidth=0,
                                    label="neutral, range of 3 GA replicates", zorder=1)
                ax.plot(g, main_run.mean(0), color=RANDOM_COLOR if cond == "random" else color(cond),
                        linewidth=2.6 if cond in ("neutral", "random") else 1.6,
                        linestyle="--" if cond == "random" else "-", label=cond, zorder=3 if cond == "neutral" else 2)
            ax.set_title(f"{term}: {title}" if row == 0 else title, fontsize=10, loc="left", color="#0b0b0b")
            ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#b5b4ae")
            ax.tick_params(colors="#52514e", labelsize=8)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
            if row == len(PANELS) - 1:
                ax.set_xlabel("Generation", fontsize=9, color="#52514e")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Lines: mean over 5 seeds (100–500). Random: E02.1's term-free random runs.",
             fontsize=8, color="#8a8985")
    fig.tight_layout(rect=(0, 0.03, 1, 0.84))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="#fcfcfb")

    # numbers behind the figure: generation 19 per condition and term
    for term, data in terms:
        print(f"{term}, last generation: " + ", ".join(
            f"{c} {data['hamming'][c].get('', next(iter(data['hamming'][c].values())))[:, -1].mean():.1f}"
            for c in sorted(data["hamming"], key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))))
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
