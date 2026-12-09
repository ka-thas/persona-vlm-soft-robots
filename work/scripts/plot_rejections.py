"""Inconsistent tournament attempts per generation, split into top/top and bottom/bottom answers.

An attempt is inconsistent when its winner is null: the judge saw the pair in both orders and answered the same
position twice ("top" both times: it prefers whatever is on top; "bottom" both times: whatever is below). The GA then
draws a new pair, so a generation's 30 tournaments can take many more attempts. One panel per term (rows) and persona
(columns); runs of the same term and persona with different seeds are averaged. Random-judge runs never reject and
are left out. Only the last session per generation counts (as in e02_analyze.py), so resumed generations aren't
double-counted. The last generation is never judged.

    mise exec -- uv run python scripts/plot_rejections.py --prefix E02.1

`--total` draws one bar per generation (both kinds added) into rejections_total.png instead of the stacked
rejections.png. Writes to out/analysis/<prefix>/ and prints a table per term and persona.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from e02_analyze import EVOLVE, ORDER, jsonl, last_session  # noqa: E402
from plot_hamming import TERMS, style  # noqa: E402

KINDS = {("top", "top"): "top/top", ("bottom", "bottom"): "bottom/bottom"}
COLORS = {"bottom/bottom": "#6250d6", "top/top": "#eda100", "other": "#8a8985"}  # validated pair; other = parse failures


def count(path):
    """Per judged generation: Counter of inconsistent attempts by kind, and the number of attempts."""
    s = json.loads((path / "settings.json").read_text())["settings"]
    inconsistent = collections.defaultdict(collections.Counter)
    attempts = collections.Counter()
    for r in last_session(jsonl(path / "tournaments.jsonl")):
        attempts[r["generation"]] += 1
        if r["winner"] is None and not r["gave_up"]:
            inconsistent[r["generation"]][KINDS.get(tuple(r["answers"]), "other")] += 1
    gens = range(max(attempts) + 1)
    return s, {k: np.array([inconsistent[g][k] for g in gens]) for k in COLORS}, np.array([attempts[g] for g in gens])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories")
    ap.add_argument("--prefix", help="every out/evolve/<prefix>_*")
    ap.add_argument("--out", type=Path, help="default out/analysis/<prefix>")
    ap.add_argument("--total", action="store_true", help="one bar per generation, both kinds added")
    args = ap.parse_args()
    paths = list(args.runs) + (sorted(EVOLVE.glob(f"{args.prefix}_*")) if args.prefix else [])
    if not paths:
        ap.error("no runs: give run directories or --prefix")

    groups = collections.defaultdict(list)  # (term, persona) -> [(seed, counts, attempts)]
    for p in paths:
        s, counts, attempts = count(p)
        if s["judge"] != "random":
            groups[(s["term"], s["persona"])].append((s["seed"], counts, attempts))
    terms = [t for t in TERMS if any(k[0] == t for k in groups)] + sorted({k[0] for k in groups} - set(TERMS))
    personas = sorted({k[1] for k in groups}, key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    def mean(arrays):
        n = min(map(len, arrays))
        return np.mean([a[:n] for a in arrays], 0)

    stats = {}
    for key, runs in groups.items():
        m = {k: mean([c[k] for _, c, _ in runs]) for k in COLORS}
        att = mean([a for _, _, a in runs])
        stats[key] = (m, att, sorted(s for s, _, _ in runs))
    xmax = max(len(a) for _, a, _ in stats.values())
    ymax = max((m["top/top"] + m["bottom/bottom"] + m["other"]).max() for m, _, _ in stats.values())
    show_other = any(m["other"].sum() > 0 for m, _, _ in stats.values())

    fig, axes = plt.subplots(len(terms), len(personas), figsize=(4.6 * len(personas), 2.6 * len(terms)),
                             sharex=True, sharey=True, squeeze=False)
    for i, term in enumerate(terms):
        for j, persona in enumerate(personas):
            ax = axes[i, j]
            style(ax)
            if (term, persona) not in stats:
                ax.set_visible(False)
                continue
            m, att, seeds = stats[(term, persona)]
            x = np.arange(len(att))
            bottom = np.zeros(len(att))
            if args.total:
                ax.bar(x, sum(m[k] for k in COLORS), width=0.8, color="#52514e", edgecolor="#fcfcfb", linewidth=1)
            for k in [] if args.total else ["bottom/bottom", "top/top"] + (["other"] if show_other else []):
                ax.bar(x, m[k], bottom=bottom, width=0.8, color=COLORS[k], edgecolor="#fcfcfb", linewidth=1,
                       label=k if k != "other" else "unparsed")
                bottom += m[k]
            share = lambda k: m[k].sum() / att.sum()
            seed_txt = f"{len(seeds)} seeds, mean" if len(seeds) > 1 else f"seed {seeds[0]}"
            ax.set_title(f"{term} · {persona}  ({seed_txt})", fontsize=10, loc="left", color="#0b0b0b")
            ax.text(0.99, 0.95, f"rejected {share('bottom/bottom') + share('top/top') + share('other'):.0%} of attempts\n"
                                f"bottom/bottom {share('bottom/bottom'):.0%} · top/top {share('top/top'):.0%}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#52514e")
            ax.set_xlim(-0.6, xmax - 0.4)
            ax.set_ylim(0, ymax * 1.25)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for ax in axes[-1]:
        ax.set_xlabel("Generation", fontsize=9, color="#52514e")
    for ax in axes[:, 0]:
        ax.set_ylabel("Inconsistent attempts", fontsize=9, color="#52514e")
    if args.total:
        fig.text(0.5, 0.99, "Inconsistent attempts (top/top + bottom/bottom)", ha="center", va="top", fontsize=11,
                 color="#0b0b0b")
    else:
        h, n = next(ax for ax in axes.flat if ax.get_visible()).get_legend_handles_labels()
        fig.legend(h, n, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(n), frameon=False, fontsize=9)
    fig.text(0.5, 0.965, "per generation; each generation has 30 accepted tournaments", ha="center", va="top",
             fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = args.out or WORK / "out" / "analysis" / (args.prefix or "e02")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rejections{'_total' if args.total else ''}.png"
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    print(path)

    print("\n| Term | Persona | Seeds | Attempts per generation | Rejected | bottom/bottom | top/top | unparsed |")
    print("|---|---|---|---|---|---|---|---|")
    for term in terms:
        for persona in personas:
            if (term, persona) in stats:
                m, att, seeds = stats[(term, persona)]
                sh = {k: m[k].sum() / att.sum() for k in COLORS}
                print(f"| {term} | {persona} | {','.join(map(str, seeds))} | {att.mean():.1f} | "
                      f"{sum(sh.values()):.2f} | {sh['bottom/bottom']:.2f} | {sh['top/top']:.2f} | {sh['other']:.2f} |")


if __name__ == "__main__":
    main()
