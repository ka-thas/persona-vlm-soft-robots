"""E01.3b: life stories against the rewording floor, and story type against single story
(thesis-notes/agent/E01.3b design.md). Prints markdown tables and writes figures to out/analysis/<run>/.

    mise exec -- uv run python scripts/e01_story_types.py --run E01.3b --compare E01.5

H3b-1  flip rate against neutral, stories pooled minus the paraphrase's (paired bootstrap over pairs)
H3b-2  flip rate between stories of different types minus within one type (paired bootstrap over pairs)
H3b-3  replication of E01.5 (--compare): the same flip rates on the robot pairs both runs share, and how often
       the two hosts give the same label for the same persona and pair
Flip = different winner among pairs both conditions decide consistently (both screen orders agree).
"""
import argparse
import collections
import itertools
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e01_analyze import CRITERION, fmt, load, norm, pair_table  # noqa: E402

WORK = Path(__file__).resolve().parents[1]
TYPES = {"child": ["child-3", "child-4"], "adult": ["adult-1", "adult-2"]}
N_BOOT = 4000
RNG = np.random.default_rng(0)

# colour follows the condition (e02_analyze.py's COLORS where it has one); the two stories of a type share a hue family
COLORS = {"neutral": "#2a78d6", "paraphrase": "#e34948", "child-3": "#c2185b", "child-4": "#e87ba4",
          "adult-1": "#00a3b8", "adult-2": "#6fc9d6", "stories pooled": "#0b0b0b"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ae")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {path}")


class Labels:
    """Winner labels (A, B or inc) per condition over a fixed list of robot pairs."""

    def __init__(self, calls, keys=None):
        self.calls = calls
        table = pair_table(calls)
        self.personas = list(dict.fromkeys(k[1] for k in table))
        robots = sorted({k[0] for k in table})
        self.robots = [r for r in robots if all((r, p) in table for p in self.personas)]
        if keys is not None:
            self.robots = [r for r in self.robots if r in keys]
        self.table = table
        self.lab = {p: np.array([table[(r, p)]["label"] for r in self.robots]) for p in self.personas}

    def flips(self, a, b, s=slice(None)):
        x, y = self.lab[a][s], self.lab[b][s]
        both = (x != "inc") & (y != "inc")
        return x[both] != y[both]

    def rate(self, a, b, s=slice(None)):
        f = self.flips(a, b, s)
        return f.mean() if len(f) else np.nan

    def pooled(self, pairs, s=slice(None)):
        f = np.concatenate([self.flips(a, b, s) for a, b in pairs])
        return f.mean() if len(f) else np.nan


def boot(fn, n_items):
    """Statistic on all items, and its 95% CI from a bootstrap over items (robot pairs)."""
    idx = np.arange(n_items)
    bs = np.array([fn(RNG.choice(idx, n_items)) for _ in range(N_BOOT)])
    return fn(idx), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def pm(est):
    v, lo, hi = est
    return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def plain(est):
    v, lo, hi = est
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="earlier runs on the same pairs (H3b-3)")
    ap.add_argument("--model", default="gemma-4-12b-it-Q4_K_M")
    args = ap.parse_args()
    out = WORK / "out" / "analysis" / args.run

    L = Labels(load(args.run, args.model))
    stories = [s for t in TYPES.values() for s in t]
    conds = ["neutral", "paraphrase"] + stories
    assert all(c in L.personas for c in conds), L.personas
    n = len(L.robots)
    print(f"run {args.run}: {n} robot pairs complete for {conds}\n")

    # ── H3b-1: stories against the paraphrase floor ─────────────────────────────────────────────────────────────
    print("## H3b-1 Stories against the rewording floor\n")
    print("Flip rate against neutral [95% CI] (n pairs both decide), and minus the paraphrase's flip rate against "
          "neutral (paired bootstrap over pairs).\n")
    print("| Condition | Flip vs neutral (n) | Δ vs paraphrase floor |")
    print("|---|---|---|")
    h1 = {}
    for c in ["paraphrase"] + stories + ["stories pooled"]:
        if c == "stories pooled":
            flip_fn = lambda s: L.pooled([("neutral", p) for p in stories], s)
            nn = sum(len(L.flips("neutral", p)) for p in stories)
        else:
            flip_fn = lambda s, c=c: L.rate("neutral", c, s)
            nn = len(L.flips("neutral", c))
        est = boot(flip_fn, n)
        delta = boot(lambda s, f=flip_fn: f(s) - L.rate("neutral", "paraphrase", s), n) if c != "paraphrase" else None
        h1[c] = (est, delta, nn)
        print(f"| {c} | {plain(est)} ({nn}) | {pm(delta) if delta else '–'} |")

    # ── H3b-2: type against story ────────────────────────────────────────────────────────────────────────────────
    within = [tuple(t) for t in TYPES.values()]
    between = list(itertools.product(*TYPES.values()))
    print("\n## H3b-2 Type against story\n")
    print("Flip rate between two stories, among pairs both decide consistently [95% CI] (n).\n")
    print("| Stories | Kind | Flip rate (n) |")
    print("|---|---|---|")
    for a, b in within + between:
        kind = "within type" if (a, b) in within else "between types"
        print(f"| {a} vs {b} | {kind} | {plain(boot(lambda s: L.rate(a, b, s), n))} ({len(L.flips(a, b))}) |")
    h2 = {"within type": boot(lambda s: L.pooled(within, s), n),
          "between types": boot(lambda s: L.pooled(between, s), n),
          "between − within": boot(lambda s: L.pooled(between, s) - L.pooled(within, s), n)}
    print()
    print("| Pooled | Flip rate [95% CI] |")
    print("|---|---|")
    for k, v in h2.items():
        print(f"| {k} | {pm(v) if '−' in k else plain(v)} |")

    # ── consistency and position bias ───────────────────────────────────────────────────────────────────────────
    print("\n## Consistency and position bias\n")
    print("Share of the robot pairs per outcome of the two screen orders.\n")
    print("| Condition | consistent | bottom/bottom | top/top |")
    print("|---|---|---|---|")
    kinds = {}
    for c in conds:
        k = collections.Counter(L.table[(r, c)]["kind"] for r in L.robots)
        cons = (k["tb"] + k["bt"]) / n
        kinds[c] = (cons, k["bb"] / n, k["tt"] / n)
        print(f"| {c} | {cons:.2f} | {k['bb'] / n:.2f} | {k['tt'] / n:.2f} |")

    # ── smaller robot ────────────────────────────────────────────────────────────────────────────────────────────
    print("\n## Smaller robot\n")
    print("Share of consistent decisions won by the robot with fewer voxels (equal sizes left out) [95% CI] (n).\n")
    print("| Condition | Smaller robot wins |")
    print("|---|---|")
    small = {}
    for c in conds:
        won = []
        for r in L.robots:
            row = L.table[(r, c)]
            va, vb = row["r0"]["traits_A"]["voxels"], row["r0"]["traits_B"]["voxels"]
            if row["label"] != "inc" and va != vb:
                won.append(row["label"] == ("A" if va < vb else "B"))
        won = np.array(won, float)
        small[c] = (boot(lambda s, w=won: w[s].mean(), len(won)), len(won))
        print(f"| {c} | {plain(small[c][0])} ({len(won)}) |")

    # ── key criteria ─────────────────────────────────────────────────────────────────────────────────────────────
    crit = {}
    for c in conds:
        texts = [L.calls[(r, c, o)]["text"] for r in L.robots for o in (0, 1)]
        crit[c] = collections.Counter(m.group(1).lower() for m in map(CRITERION.search, texts) if m)
    words = list(dict.fromkeys(w for c in conds for w, _ in crit[c].most_common(4)))

    # ── H3b-3: replication of E01.5 ──────────────────────────────────────────────────────────────────────────────
    rep = None
    if args.compare:
        calls = {}
        for run in args.compare:
            calls.update({k: v for k, v in load(run, args.model).items() if k[0].startswith("adorably/")})
        E = Labels(calls)
        shared = [r for r in E.robots if r in set(L.robots)]
        S = Labels(L.calls, keys=set(shared))
        E = Labels(calls, keys=set(shared))
        common = [c for c in ["paraphrase"] + stories if c in E.personas]
        print(f"\n## H3b-3 Replication of {' + '.join(args.compare)}\n")
        print(f"The {len(shared)} adorably robot pairs both runs judged. Flip rate against neutral (n), "
              f"on each host.\n")
        print(f"| Condition | {' + '.join(args.compare)} | {args.run}, same pairs | {args.run}, all {n} pairs |")
        print("|---|---|---|---|")
        rep = {}
        for c in common:
            e, s = boot(lambda x: E.rate("neutral", c, x), len(shared)), boot(lambda x: S.rate("neutral", c, x), len(shared))
            rep[c] = (e, s, len(E.flips("neutral", c)), len(S.flips("neutral", c)))
            print(f"| {c} | {plain(e)} ({rep[c][2]}) | {plain(s)} ({rep[c][3]}) | {plain(h1[c][0])} ({h1[c][2]}) |")
        print("\nSame label (A, B or inc) on both hosts for the same persona and pair, and same winner among pairs "
              "both hosts decide.\n")
        print("| Condition | Same label | Same winner (n) |")
        print("|---|---|---|")
        for c in ["neutral"] + common:
            x, y = E.lab[c], S.lab[c]
            both = (x != "inc") & (y != "inc")
            print(f"| {c} | {(x == y).mean():.2f} | {(x[both] == y[both]).mean():.2f} ({both.sum()}) |")

    # ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────
    # 1. the two hypothesis tests on one Δ-flip-rate scale
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True, gridspec_kw={"width_ratios": [5, 3], "wspace": 0.12})
    rows = stories + ["stories pooled"]
    for i, c in enumerate(rows):
        v, lo, hi = h1[c][1]
        a1.plot([lo, hi], [i, i], color=COLORS[c], linewidth=2, solid_capstyle="round")
        a1.scatter([v], [i], s=64 if c == "stories pooled" else 44, color=COLORS[c], zorder=3,
                   marker="D" if c == "stories pooled" else "o", edgecolors=SURFACE, linewidths=1.5)
    a1.set_yticks(range(len(rows)), rows)
    a1.set_title("H3b-1  Flip rate vs neutral, minus the paraphrase floor", fontsize=10, loc="left", color=INK)
    rows2 = ["between − within"]
    for i, k in enumerate(rows2):
        v, lo, hi = h2[k]
        a2.plot([lo, hi], [i, i], color=INK, linewidth=2, solid_capstyle="round")
        a2.scatter([v], [i], s=64, marker="D", color=INK, zorder=3, edgecolors=SURFACE, linewidths=1.5)
        a2.text(v, i - 0.18, "between types − within type", ha="center", va="bottom", fontsize=9, color=INK2)
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    a2.set_ylim(-1, 1)
    a2.invert_yaxis()
    a2.set_title("H3b-2  Type vs story", fontsize=10, loc="left", color=INK)
    for ax in (a1, a2):
        style(ax)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--", zorder=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    a1.invert_yaxis()
    fig.supxlabel("Δ flip rate  (95% CI, paired bootstrap over robot pairs)", fontsize=9, color=INK2, y=0.02)
    fig.text(0.01, -0.06, f"{args.run}, adorably, Gemma 4 12B, {n} robot pairs. Right of the dashed line = more "
             "winner changes than the comparison.", fontsize=8, color=MUTED)
    save(fig, out / "hypotheses.png")

    # 2. pairwise flip-rate matrix
    m = np.full((len(conds), len(conds)), np.nan)
    nn = np.zeros_like(m, dtype=int)
    for i, a in enumerate(conds):
        for j, b in enumerate(conds):
            if i != j:
                m[i, j], nn[i, j] = L.rate(a, b), len(L.flips(a, b))
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f3f8fe", "#86b6ef", "#2a78d6", "#184f95"]), vmin=0, vmax=0.4)
    for i in range(len(conds)):
        for j in range(len(conds)):
            if i == j:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#efeeea"))
                continue
            ax.text(j, i, f"{m[i, j]:.2f}\n({nn[i, j]})", ha="center", va="center", fontsize=8,
                    color=SURFACE if m[i, j] > 0.25 else INK)
    for t in TYPES.values():  # outline the within-type cells
        i, j = conds.index(t[0]), conds.index(t[1])
        for a, b in ((i, j), (j, i)):
            ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, fill=False, edgecolor=INK, linewidth=1.6))
    ax.set_xticks(range(len(conds)), conds, rotation=35, ha="right")
    ax.set_yticks(range(len(conds)), conds)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("flip rate", fontsize=9, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Flip rate between conditions (n pairs both decide)\noutlined: two stories of one type",
                 fontsize=10, loc="left", color=INK)
    save(fig, out / "flip_matrix.png")

    # 3. consistency and position bias, and the smaller-robot share
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    parts = [("consistent", "#2a78d6"), ("bottom/bottom", "#eb6834"), ("top/top", "#eda100")]
    for i, c in enumerate(conds):
        left = 0
        for (name, col), v in zip(parts, kinds[c]):
            a1.barh(i, v, left=left, color=col, height=0.62, edgecolor=SURFACE, linewidth=2,
                    label=name if i == 0 else None)
            if v >= 0.08:
                a1.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if name == "consistent" else INK)
            left += v
    a1.set_xlim(0, 1)
    a1.legend(ncol=3, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    a1.set_title("Outcome of the two screen orders, share of pairs", fontsize=10, loc="left", color=INK, pad=22)
    for i, c in enumerate(conds):
        (v, lo, hi), k = small[c]
        a2.plot([lo, hi], [i, i], color=COLORS[c], linewidth=2, solid_capstyle="round")
        a2.scatter([v], [i], s=44, color=COLORS[c], zorder=3, edgecolors=SURFACE, linewidths=1.5)
        a2.text(1.0, i, f"n={k}", fontsize=8, color=MUTED, va="center", ha="right")
    a2.axvline(0.5, color=MUTED, linewidth=1, linestyle="--", zorder=0)
    a2.set_xlim(0.3, 1.0)
    a2.set_title("Smaller robot wins, share of decided pairs (95% CI)", fontsize=10, loc="left", color=INK, pad=22)
    a1.set_yticks(range(len(conds)), conds)
    a1.invert_yaxis()
    for ax in (a1, a2):
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    save(fig, out / "consistency_size.png")

    # 4. key criteria
    share = np.array([[crit[c][w] / max(1, sum(crit[c].values())) for w in words] for c in conds])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#fcfcfb", "#b7d3f6", "#3987e5", "#184f95"]), vmin=0, vmax=0.45, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(words)):
            if share[i, j] >= 0.03:
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if share[i, j] > 0.25 else INK)
    ax.set_xticks(range(len(words)), words, rotation=40, ha="right")
    ax.set_yticks(range(len(conds)), conds)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Key criterion words, share of each condition's replies (top 4 words per condition)",
                 fontsize=10, loc="left", color=INK)
    save(fig, out / "criteria.png")

    # 5. replication
    if rep:
        fig, ax = plt.subplots(figsize=(7, 2.9))
        cs = list(rep)
        for i, c in enumerate(cs):
            for off, (est, k), mk, lab in ((-0.14, (rep[c][0], rep[c][2]), "s", f"{' + '.join(args.compare)} (blitzen/donner)"),
                                            (0.14, (rep[c][1], rep[c][3]), "o", f"{args.run} (kodama), same pairs")):
                v, lo, hi = est
                ax.plot([lo, hi], [i + off] * 2, color=COLORS[c], linewidth=2, solid_capstyle="round")
                ax.scatter([v], [i + off], s=44, marker=mk, color=COLORS[c] if mk == "o" else SURFACE,
                           edgecolors=COLORS[c], linewidths=1.8, zorder=3, label=lab if i == 0 else None)
                ax.text(hi + 0.02, i + off, f"n={k}", fontsize=7.5, color=MUTED, va="center")
        ax.set_yticks(range(len(cs)), cs)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 0.9)
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        leg = ax.legend(fontsize=8, frameon=False, loc="upper right")
        for h, filled in zip(leg.legend_handles, (False, True)):
            h.set_facecolor(INK2 if filled else SURFACE)
            h.set_edgecolor(INK2)
        ax.set_xlabel("flip rate against neutral (95% CI)", fontsize=9, color=INK2)
        ax.set_title(f"H3b-3  Same {len(shared)} pairs, two hosts", fontsize=10, loc="left", color=INK)
        save(fig, out / "replication.png")


if __name__ == "__main__":
    main()
