"""Mean pairwise Hamming distance per generation, one panel per term, every run of the term in it (Miyazaki's Fig. 3
for our GA runs). Optionally with Miyazaki's archive runs of the same term for comparison.

The metric is Miyazaki's (make_figure.ipynb, Fig. 3): for every robot the mean number of differing genes to each other
robot of its generation, averaged over the population, which equals the mean over all pairs. `--genes all` compares
all 98 genes as he did, including the real-valued phase genes, which differ between almost any two robots unless
copied from a common parent and are inert for non-actuator voxels. `--genes voxels` (default) compares only the 49
voxel types, as e02_analyze.py does, so 0 means identical bodies.

    mise exec -- uv run python scripts/plot_hamming.py --prefix E02.1
    mise exec -- uv run python scripts/plot_hamming.py --prefix E02.1 --genes all --archive out/miyazaki_archive

The archive is the ADVERB_*_results/ADVERB_*_genotype folders of Miyazaki's data (on kodama in
~/master-thesis/repo/miyazaki; out/miyazaki_archive/ holds a copy of just those). Seed 100 shares our generation 0,
so it is drawn as its own line; the other seeds show as a band (min to max over the five seeds). `--xmax 14` zooms in
on our 15 generations. Writes hamming_<genes>.png to out/analysis/<prefix>/, and with --archive also archive_hamming_<genes>.png, his Fig. 3
redrawn (all terms and seeds), to check the metric against the paper.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from e02_analyze import EVOLVE, ORDER, RANDOM_COLOR, color  # noqa: E402

TERMS = ["dynamically", "weirdly", "motionlessly", "beautifully", "adorably", "solemnly"]
SEEDS = [100, 200, 300, 400, 500]
ARCHIVE_COLOR = "#0b0b0b"


def genes(genotypes, which):
    a = np.array(genotypes, float)
    return a[:, 0::2] if which == "voxels" else a


def mean_hamming(g):
    d = (g[:, None, :] != g[None, :, :]).sum(-1)
    return d[np.triu_indices(len(g), 1)].mean()


def our_run(path, which):
    s = json.loads((path / "settings.json").read_text())["settings"]
    gens = sorted(path.glob("generations/gen_*.json"))
    curve = [mean_hamming(genes([r["genotype"] for r in json.loads(g.read_text())], which)) for g in gens]
    return {"term": s["term"], "seed": s["seed"], "condition": "random" if s["judge"] == "random" else s["persona"],
            "curve": np.array(curve)}


def archive_run(archive, term, seed, which):
    base = archive / f"ADVERB_{term}_SEED_{seed}_results" / f"ADVERB_{term}_SEED_{seed}_genotype"
    n = len(list(base.glob("*_generation*.json")))
    if n == 0:
        return None
    return np.array([mean_hamming(genes([r["genotype"] for r in json.load(open(base / f"ADVERB_{term}_SEED_{seed}_generation{k}.json"))], which))
                     for k in range(n)])


def style(ax):
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ae")
    ax.tick_params(colors="#52514e", labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path, help="run directories")
    ap.add_argument("--prefix", help="every out/evolve/<prefix>_*")
    ap.add_argument("--genes", choices=["voxels", "all"], default="voxels")
    ap.add_argument("--archive", type=Path, help="folder with Miyazaki's ADVERB_*_results")
    ap.add_argument("--xmax", type=int, help="last generation shown (default: the longest run); adds _x<N> to the file name")
    ap.add_argument("--out", type=Path, help="default out/analysis/<prefix>")
    args = ap.parse_args()
    paths = list(args.runs) + (sorted(EVOLVE.glob(f"{args.prefix}_*")) if args.prefix else [])
    if not paths:
        ap.error("no runs: give run directories or --prefix")
    out = args.out or WORK / "out" / "analysis" / (args.prefix or "e02")
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [our_run(p, args.genes) for p in paths]
    terms = [t for t in TERMS if any(r["term"] == t for r in runs)] + \
            sorted({r["term"] for r in runs} - set(TERMS))
    rank = lambda c: ORDER.index(c) if c in ORDER else len(ORDER)
    multi_seed = len({r["seed"] for r in runs}) > 1
    archive = {}
    if args.archive:
        for t in terms:
            curves = {s: archive_run(args.archive, t, s, args.genes) for s in SEEDS}
            archive[t] = {s: c for s, c in curves.items() if c is not None}
    ymax = max([r["curve"].max() for r in runs] + [c.max() for a in archive.values() for c in a.values()])
    xmax = args.xmax or max([len(r["curve"]) - 1 for r in runs] + [len(c) - 1 for a in archive.values() for c in a.values()])

    cols = min(2, len(terms))
    rows = -(-len(terms) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.6 * rows), sharex=True, sharey=True, squeeze=False)
    for ax, term in zip(axes.flat, terms):
        if archive.get(term):
            arch = archive[term]
            n = min(len(c) for c in arch.values())
            stack = np.array([c[:n] for c in arch.values()])
            ax.fill_between(range(n), stack.min(0), stack.max(0), color=ARCHIVE_COLOR, alpha=0.08, linewidth=0,
                            label=f"Miyazaki, {len(arch)} seeds (range)")
            if 100 in arch:
                ax.plot(arch[100], color=ARCHIVE_COLOR, linewidth=1.2, linestyle=":", label="Miyazaki s100")
        for r in sorted((r for r in runs if r["term"] == term), key=lambda r: (rank(r["condition"]), r["seed"])):
            name = f"{r['condition']} s{r['seed']}" if multi_seed else r["condition"]
            ax.plot(r["curve"], color=color(r["condition"]), linewidth=2,
                    linestyle="--" if r["condition"] == "random" else "-", label=name)
        ax.set_title(term, fontsize=11, loc="left", color="#0b0b0b")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax * 1.05)
        style(ax)
    for ax in axes.flat[len(terms):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Generation", fontsize=9, color="#52514e")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Mean pairwise Hamming ({'49 voxel genes' if args.genes == 'voxels' else 'all 98 genes'})",
                      fontsize=9, color="#52514e")
    handles, names = {}, []
    for ax in axes.flat:
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in handles:
                handles[n] = h
                names.append(n)
    fig.legend([handles[n] for n in names], names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(names), 6),
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / f"hamming_{args.genes}{f'_x{args.xmax}' if args.xmax else ''}.png"
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)
    print(path)

    # --- the archive alone, all terms: his Fig. 3 in one figure
    if args.archive:
        aterms = [t for t in TERMS + ["RANDOM"] if (args.archive / f"ADVERB_{t}_SEED_100_results").exists()]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
        curves = {t: {s: archive_run(args.archive, t, s, args.genes) for s in SEEDS} for t in aterms}
        top = max(c.max() for d in curves.values() for c in d.values() if c is not None)
        for ax, t in zip(axes.flat, aterms):
            cs = [c for c in curves[t].values() if c is not None]
            for s, c in curves[t].items():
                if c is not None:
                    ax.plot(c, linestyle="--", linewidth=1, alpha=0.8, label=f"s{s}")
            n = min(len(c) for c in cs)
            ax.plot(np.mean([c[:n] for c in cs], 0), color=ARCHIVE_COLOR, linewidth=2.5, label="mean")
            ax.set_title(t, fontsize=11, loc="left", color="#0b0b0b")
            ax.set_ylim(0, top * 1.05)
            style(ax)
        for ax in axes[-1]:
            ax.set_xlabel("Generation", fontsize=9, color="#52514e")
        h, n = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, n, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(n), frameon=False, fontsize=9)
        fig.suptitle(f"Miyazaki's archive: mean pairwise Hamming ({args.genes} genes)", fontsize=11, y=0.94, color="#0b0b0b")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        path = out / f"archive_hamming_{args.genes}.png"
        fig.savefig(path, dpi=150, facecolor="#fcfcfb")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
