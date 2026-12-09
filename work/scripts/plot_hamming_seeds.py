"""Mean pairwise Hamming distance per generation, one panel per seed, over Miyazaki's archive runs of the same seed.

A seed gives the same generation 0 in our GA and in his archive, so his runs of that seed (all his terms, grey; his
RANDOM, dotted) are the natural reference for a term he never ran, such as beautifully. A last panel shows the mean
over seeds. Metric as in plot_hamming.py (49 voxel genes).

    mise exec -- uv run python scripts/plot_hamming_seeds.py --prefix E02.1_beautifully --archive out/miyazaki_archive --xmax 19

Writes hamming_by_seed_x<XMAX>.png to out/analysis/<prefix>/ and prints the mean curves at a few generations.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from e02_analyze import EVOLVE, ORDER, color  # noqa: E402
from plot_hamming import SEEDS, TERMS, archive_run, our_run, style  # noqa: E402


def mean(curves):
    n = min(map(len, curves))
    return np.mean([c[:n] for c in curves], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="every out/evolve/<prefix>_*")
    ap.add_argument("--archive", type=Path, required=True, help="folder with Miyazaki's ADVERB_*_results")
    ap.add_argument("--xmax", type=int, default=49)
    ap.add_argument("--mark", type=int, default=14, help="generation marked with a vertical line")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    runs = [our_run(p, "voxels") for p in sorted(EVOLVE.glob(f"{args.prefix}_*"))]
    seeds = sorted({r["seed"] for r in runs})
    conds = sorted({r["condition"] for r in runs}, key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))
    ours = {(r["seed"], r["condition"]): r["curve"] for r in runs}
    terms = [t for t in TERMS if (args.archive / f"ADVERB_{t}_SEED_{SEEDS[0]}_results").exists()]
    arch = {(s, t): archive_run(args.archive, t, s, "voxels") for s in seeds for t in terms + ["RANDOM"]}

    def draw(ax, mine, theirs, rnd, title):
        for i, c in enumerate(theirs):
            ax.plot(c, color="#0b0b0b", alpha=0.18, linewidth=1,
                    label=f"Miyazaki, his {len(theirs)} terms" if i == 0 else None)
        ax.plot(rnd, color="#0b0b0b", linewidth=1.2, linestyle=":", label="Miyazaki, RANDOM")
        for c in conds:
            if c in mine:
                ax.plot(mine[c], color=color(c), linewidth=2.2, linestyle="--" if c == "random" else "-", label=c)
        ax.set_title(title, fontsize=11, loc="left", color="#0b0b0b")
        ax.axvline(args.mark, color="#b5b4ae", linewidth=0.8, linestyle="-.")
        style(ax)

    n = len(seeds) + 1
    cols = 3
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.75 * rows), sharex=True, sharey=True, squeeze=False)
    for ax, s in zip(axes.flat, seeds):
        draw(ax, {c: ours[(s, c)] for c in conds if (s, c) in ours}, [arch[(s, t)] for t in terms],
             arch[(s, "RANDOM")], f"seed {s}")
    means = {c: mean([ours[(s, c)] for s in seeds if (s, c) in ours]) for c in conds}
    arch_means = {t: mean([arch[(s, t)] for s in seeds]) for t in terms + ["RANDOM"]}
    draw(axes.flat[len(seeds)], means, [arch_means[t] for t in terms], arch_means["RANDOM"], "mean over seeds")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes.flat:
        ax.set_xlim(0, args.xmax)
        ax.set_ylim(0, 45)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for ax in axes[-1]:
        ax.set_xlabel("Generation", fontsize=9, color="#52514e")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean pairwise Hamming (49 voxel genes)", fontsize=9, color="#52514e")
    h, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = WORK / "out" / "analysis" / args.prefix
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"hamming_by_seed_x{args.xmax}.png"
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    print(path)

    gens = [g for g in (0, 5, 10, 14, 19, 49) if g <= args.xmax]
    print("| Mean over seeds | " + " | ".join(f"gen {g}" for g in gens) + " |\n|---|" + "---|" * len(gens))
    for name, c in [*means.items(), *((f"Miyazaki {t}", c) for t, c in arch_means.items())]:
        print(f"| {name} | " + " | ".join(f"{c[g]:.1f}" if g < len(c) else "" for g in gens) + " |")


if __name__ == "__main__":
    main()
