"""E02.3 analysis: how each persona rates every persona's evolved robots (thesis-notes/agent/E02.3 design.md).

    .venv/bin/python scripts/e02_cross_analyze.py                 # logs of e02_cross_eval.py, no model needed
    .venv/bin/python scripts/e02_cross_analyze.py --boot 500      # quicker

Reads out/E02.3/<model>/<run>/calls*.jsonl of stage 1 (--gen0, final robots against generation 0) and stage 2
(--h2h, head to head). Score of one judge on one robot pair, from its two screen orders: 1 if both pick robot a (the
evolved robot in stage 1, the first population's robot in stage 2), 0 if both pick b, 0.5 if they disagree or an
answer doesn't parse. Soft score: p(a) from the answer token's probabilities, averaged over the two orders.

Stage 1, with W[J, P] = judge J's mean score on population P's robots and the 8 story judges and populations:
  D_P      W[P, P] minus the mean of the other story judges on P (claim A as designed: population effects cancel)
  D_int    the judge x population interaction at [P, P]: W with judge and population means removed. Also removes a
           judge's general leniency, which D keeps (a judge that likes every evolved robot gets D > 0)
  type     interaction at [P, partner] (the other story of P's type) vs its mean over the other types' populations
  B_P      W[P, P] minus the mean of W[P, Q] over the other story populations (claim B)
  size     own-population effect from a linear model with judge and population effects, then also with each judge's
           own slope on the voxel difference (robot a minus robot b): how much of the effect is a taste for size
Stage 2: H[J; P vs Q] = judge J's mean score on P's robots against Q's. Owner contrast H[P] - H[Q] > 0 means each owner
favours its own robots. Null: neutral judging neutral against its noise references (ga1, ga2) should give 0.5.

CIs: bootstrap over seeds, then robot pairs within each drawn seed; one draw serves every judge and population
(paired design). p-values for D and D_int: judge labels shuffled among the story judges within each robot pair.
Writes markdown to stdout and scores.csv plus figures to out/analysis/E02.3/.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
STORIES = ["child-3", "child-4", "adult-1", "adult-2", "artist-1", "artist-2", "engineer-3", "engineer-4"]  # as in
JUDGES = STORIES + ["neutral"]                                                                            # e02_cross_eval
POPS = STORIES + ["neutral", "neutral_ga1", "neutral_ga2", "random"]
GA = ["neutral_ga1", "neutral_ga2"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"


def kind(p):
    return p.split("-")[0]


PARTNER = [next(q for q in range(8) if q != j and kind(STORIES[q]) == kind(STORIES[j])) for j in range(8)]
OTHER_TYPES = [[q for q in range(8) if kind(STORIES[q]) != kind(STORIES[j])] for j in range(8)]


# ── Calls to scores ─────────────────────────────────────────────────────────

def load_calls(run_dir):
    """The last good call per (unit, judge, order), from every calls*.jsonl of a run."""
    files = sorted(run_dir.glob("calls*.jsonl"))
    if not files:
        sys.exit(f"no calls*.jsonl in {run_dir}")
    calls = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if "error" not in r:
                    calls[r["unit"], r["judge"], r["order"]] = r
    return calls


def chose_a(r):
    if r.get("selection") not in ("top", "bottom"):
        return None
    return (r["selection"] == "top") == (r["top"] == "a")


def p_a(r):
    pt, pb = r.get("p_top"), r.get("p_bottom")
    if pt is None or pb is None or pt + pb <= 0:
        return 0.5
    p = pt / (pt + pb)
    return p if r["top"] == "a" else 1 - p


def score_pairs(calls, pairs_file):
    """One row per (robot pair, judge) with both orders logged; prints how many expected pairs are missing."""
    rows = []
    for (unit, judge, order), r0 in calls.items():
        r1 = calls.get((unit, judge, 1))
        if order != 0 or r1 is None:
            continue
        a0, a1 = chose_a(r0), chose_a(r1)
        if None in (a0, a1):
            score, pattern = 0.5, "unparsed"
        elif a0 == a1:
            score, pattern = float(a0), "consistent"
        else:  # order 0 shows a on top, order 1 shows b on top
            score, pattern = 0.5, "top/top" if r0["selection"] == "top" else "bottom/bottom"
        rows.append({"stage": r0["stage"], "seed": r0["seed"], "index": r0["index"], "unit": unit,
                     "pop_a": r0["pop_a"], "pop_b": r0["pop_b"], "judge": judge, "score": score,
                     "soft": (p_a(r0) + p_a(r1)) / 2, "pattern": pattern,
                     "tokens": (r0["usage"]["completion_tokens"] + r1["usage"]["completion_tokens"]) / 2,
                     "voxels_a": r0["traits_a"]["voxels"], "voxels_b": r0["traits_b"]["voxels"]})
    if pairs_file.exists():
        units = json.loads(pairs_file.read_text())["units"]
        expected = sum(len(u["judges"]) for u in units)
        if len(rows) < expected:
            print(f"**{pairs_file.parent.name}: {expected - len(rows)} of {expected} judged pairs missing**\n")
    return rows


# ── Resampling ──────────────────────────────────────────────────────────────

def draw(ns, n, rng):
    return rng.integers(0, ns, ns), rng.integers(0, n, (ns, n))


def apply(arr, d):
    """arr[seed, ..., index] under a draw: the drawn seeds, then the drawn robot indices within each."""
    seeds, idx = d
    sub = arr[seeds]
    idx = idx.reshape((len(seeds),) + (1,) * (arr.ndim - 2) + (idx.shape[1],))
    return np.take_along_axis(sub, np.broadcast_to(idx, sub.shape[:-1] + idx.shape[-1:]), axis=-1)


def bootstrap(arrays, fn, n_boot, rng):
    """Point estimate and 95% percentile CI of every entry of fn(*arrays), arrays resampled together."""
    point = fn(*arrays)
    ns, n = arrays[0].shape[0], arrays[0].shape[-1]
    draws = []
    for _ in range(n_boot):
        d = draw(ns, n, rng)
        draws.append(fn(*(apply(a, d) for a in arrays)))
    ci = {k: np.percentile(np.array([x[k] for x in draws]), [2.5, 97.5], axis=0) for k in point}
    return point, ci


# ── Stage 1 ─────────────────────────────────────────────────────────────────

def gen0_arrays(rows, key):
    """S[seed, judge, population, robot index] of scores, V[seed, population, robot index] of voxel differences."""
    seeds = sorted({r["seed"] for r in rows})
    n = max(r["index"] for r in rows) + 1
    S = np.full((len(seeds), len(JUDGES), len(POPS), n), np.nan)
    V = np.full((len(seeds), len(POPS), n), np.nan)
    for r in rows:
        s, p = seeds.index(r["seed"]), POPS.index(r["pop_a"])
        S[s, JUDGES.index(r["judge"]), p, r["index"]] = r[key]
        V[s, p, r["index"]] = r["voxels_a"] - r["voxels_b"]
    if np.isnan(S).any():
        sys.exit(f"stage 1: {int(np.isnan(S).sum())} judged pairs missing; finish the run first")
    return S, V, seeds


def stage1(S):
    """Every stage-1 measure from S[seed, judge, population, index]."""
    W = S.mean(axis=(0, 3))
    s_idx = [POPS.index(p) for p in STORIES]
    Ws = W[:8][:, s_idx]
    others = (Ws.sum(0, keepdims=True) - Ws) / 7
    D = np.diag(Ws - others)
    I = Ws - Ws.mean(1, keepdims=True) - Ws.mean(0, keepdims=True) + Ws.mean()
    Dint = np.diag(I)
    same = np.array([I[j, PARTNER[j]] for j in range(8)])
    cross = np.array([I[j, OTHER_TYPES[j]].mean() for j in range(8)])
    B = np.array([Ws[j, j] - np.delete(Ws[j], j).mean() for j in range(8)])
    nj, pn = JUDGES.index("neutral"), POPS.index("neutral")
    pga = [POPS.index(g) for g in GA]
    stories_on = lambda p: W[:8, p].mean()
    vlm = [POPS.index(p) for p in POPS if p != "random"]
    return {"W": W, "I": I, "D": D, "D pooled": D.mean(), "Dint": Dint, "Dint pooled": Dint.mean(),
            "same": same, "cross": cross, "same-cross": same - cross, "same-cross pooled": (same - cross).mean(),
            "B": B, "B pooled": B.mean(),
            "neutral own": W[nj, pn] - stories_on(pn), "neutral ga": np.mean([W[nj, g] - stories_on(g) for g in pga]),
            "neutral own-ga": W[nj, pn] - W[nj, pga].mean(),
            "vlm-random": W[:, vlm].mean(1) - W[:, POPS.index("random")]}


def permutation(S, n_perm, rng):
    """One-sided p-values for D and D_int: story judges' labels shuffled within each robot pair."""
    obs = stage1(S)
    keys = ["D", "D pooled", "Dint", "Dint pooled"]
    hits = {k: np.zeros_like(np.asarray(obs[k], float)) for k in keys}
    for _ in range(n_perm):
        P = S.copy()
        P[:, :8] = np.take_along_axis(S[:, :8], rng.random(S[:, :8].shape).argsort(axis=1), axis=1)
        m = stage1(P)
        for k in keys:
            hits[k] += np.asarray(m[k]) >= np.asarray(obs[k]) - 1e-12
    return {k: (hits[k] + 1) / (n_perm + 1) for k in keys}


def size_model(S, V):
    """Own-population coefficient of a linear model of the score (story judges on story populations), with judge and
    population effects; then also with one voxel-difference slope per judge. Also the mean of those slopes."""
    s_idx = [POPS.index(p) for p in STORIES]
    y = S[:, :8][:, :, s_idx]                                       # seed, judge, population, index
    dv = np.broadcast_to(V[:, s_idx][:, None], y.shape) / 10        # per 10 voxels
    J = np.broadcast_to(np.arange(8)[None, :, None, None], y.shape)
    P = np.broadcast_to(np.arange(8)[None, None, :, None], y.shape)
    y, dv, J, P = y.ravel(), dv.ravel(), J.ravel(), P.ravel()
    eye = np.eye(8)
    base = np.column_stack([(J == P).astype(float), eye[J], eye[P][:, 1:]])
    with_size = np.column_stack([base, eye[J] * dv[:, None]])
    b0 = np.linalg.lstsq(base, y, rcond=None)[0]
    b1 = np.linalg.lstsq(with_size, y, rcond=None)[0]
    return {"own": b0[0], "own | size": b1[0], "size slope": b1[-8:].mean()}


# ── Stage 2 ─────────────────────────────────────────────────────────────────

def h2h_arrays(rows, key):
    """A[seed, k, index] for every (P, Q, judge) k, in a fixed order."""
    seeds = sorted({r["seed"] for r in rows})
    n = max(r["index"] for r in rows) + 1
    ks = sorted({(r["pop_a"], r["pop_b"], r["judge"]) for r in rows},
                key=lambda k: (POPS.index(k[0]), POPS.index(k[1]), JUDGES.index(k[2])))
    A = np.full((len(seeds), len(ks), n), np.nan)
    for r in rows:
        A[seeds.index(r["seed"]), ks.index((r["pop_a"], r["pop_b"], r["judge"])), r["index"]] = r[key]
    if np.isnan(A).any():
        sys.exit(f"stage 2: {int(np.isnan(A).sum())} judged pairs missing; finish the run first")
    return A, ks


def owner(pop):
    return pop.split("_ga")[0]


def stage2(A, ks):
    H = A.mean(axis=(0, 2))
    at = {k: i for i, k in enumerate(ks)}
    pairs = list(dict.fromkeys((p, q) for p, q, _ in ks))
    contrast = np.array([H[at[p, q, owner(p)]] - H[at[p, q, owner(q)]] if owner(p) != owner(q)
                         else H[at[p, q, owner(p)]] - 0.5 for p, q in pairs])  # one owner: the null, H - 0.5
    real = np.array([owner(p) != owner(q) for p, q in pairs])
    story_pairs = [i for i, (p, q) in enumerate(pairs) if "neutral" not in (owner(p), owner(q))]
    return {"H": H, "contrast": contrast, "contrast pooled": contrast[real].mean(),
            "contrast stories": contrast[story_pairs].mean(),
            "contrast vs neutral": np.nanmean([c for (p, q), c in zip(pairs, contrast) if owner(q) == "neutral"])}


# ── Output ──────────────────────────────────────────────────────────────────

def f(x, d=2):
    return f"{x:+.{d}f}" if x < 0 or x > 0 else f"{0:.{d}f}"


def ci(c, i=None):
    lo, hi = (c[0], c[1]) if i is None else (c[0][i], c[1][i])
    return f"[{f(lo)}, {f(hi)}]"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---" * len(header) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def judge_table(rows):
    out = []
    for j in JUDGES:
        mine = [r for r in rows if r["judge"] == j]
        share = lambda p: sum(r["pattern"] == p for r in mine) / len(mine)
        # reply length: median split of the pairs by mean tokens of their two calls
        med = np.median([r["tokens"] for r in mine])
        cons = lambda rs: sum(r["pattern"] == "consistent" for r in rs) / len(rs)
        out.append([j, len(mine), f"{share('consistent'):.2f}", f"{share('top/top'):.2f}",
                    f"{share('bottom/bottom'):.2f}", f"{share('unparsed'):.2f}",
                    f"{np.mean([r['tokens'] for r in mine]):.0f}",
                    f"{cons([r for r in mine if r['tokens'] <= med]):.2f}",
                    f"{cons([r for r in mine if r['tokens'] > med]):.2f}"])
    table(["Judge", "Pairs", "Consistent", "top/top", "bottom/bottom", "Unparsed", "Tokens",
           "Consistent (short half)", "Consistent (long half)"], out)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ae")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_matrices(W, I, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [12, 8.6]})
    seq = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#86b6ef", "#2a78d6", "#184f95"])
    im = a1.imshow(W, cmap=seq, vmin=0, vmax=1)
    for (j, p), v in np.ndenumerate(W):
        a1.text(p, j, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
    for j in range(len(JUDGES)):  # own population
        a1.add_patch(Rectangle((POPS.index(JUDGES[j]) - 0.5, j - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    a1.set_xticks(range(len(POPS)), [p.replace("neutral_", "") for p in POPS], rotation=45, ha="right")
    a1.set_yticks(range(len(JUDGES)), JUDGES)
    a1.set_xlabel("population (generation 19)", fontsize=9, color=INK2)
    a1.set_ylabel("judge", fontsize=9, color=INK2)
    a1.set_title("Win rate against generation 0", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=a1, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7, colors=INK2)

    lim = max(0.05, np.abs(I).max())
    div = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    im2 = a2.imshow(I, cmap=div, vmin=-lim, vmax=lim)
    for (j, p), v in np.ndenumerate(I):
        a2.text(p, j, f"{v:+.2f}", ha="center", va="center", fontsize=7, color=INK)
    for j in range(8):
        a2.add_patch(Rectangle((j - 0.5, j - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    a2.set_xticks(range(8), STORIES, rotation=45, ha="right")
    a2.set_yticks(range(8), STORIES)
    a2.set_xlabel("population", fontsize=9, color=INK2)
    a2.set_title("Judge x population interaction (red: likes it more than the others do)", fontsize=10, loc="left",
                 color=INK)
    fig.colorbar(im2, ax=a2, fraction=0.045, pad=0.02).ax.tick_params(labelsize=7, colors=INK2)
    for ax in (a1, a2):
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_effects(p1, c1, pairs, p2, c2, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.35]})
    labels = STORIES + ["pooled"]
    for k, (key, off, mk, name) in enumerate([("Dint", -0.12, "o", "interaction (D_int)"),
                                               ("D", 0.12, "D", "as designed (D)")]):
        vals = np.append(p1[key], p1[f"{key} pooled"])
        lo = np.append(c1[key][0], c1[f"{key} pooled"][0])
        hi = np.append(c1[key][1], c1[f"{key} pooled"][1])
        y = np.arange(len(labels)) + off
        col = INK if k == 0 else MUTED
        a1.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt=mk, color=col, ms=6, lw=1.4, capsize=0, label=name)
    a1.axvline(0, color="#b5b4ae", lw=1)
    a1.set_yticks(range(len(labels)), labels)
    a1.invert_yaxis()
    a1.set_title("Stage 1: own-population preference (95% CI)", fontsize=10, loc="left", color=INK)
    a1.set_xlabel("win-rate difference", fontsize=9, color=INK2)
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    style(a1)

    keep = [i for i, (p, q) in enumerate(pairs) if owner(p) != owner(q)]
    vals, lo, hi = p2["contrast"][keep], c2["contrast"][0][keep], c2["contrast"][1][keep]
    names = [f"{p} vs {q}" for i, (p, q) in enumerate(pairs) if i in keep]
    vals, lo, hi = np.append(vals, p2["contrast pooled"]), np.append(lo, c2["contrast pooled"][0]), \
        np.append(hi, c2["contrast pooled"][1])
    names.append("pooled")
    y = np.arange(len(names))
    a2.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="o", color=INK, ms=5, lw=1.4, capsize=0)
    a2.axvline(0, color="#b5b4ae", lw=1)
    a2.set_yticks(y, names, fontsize=7)
    a2.invert_yaxis()
    a2.set_title("Stage 2: owner contrast H[P] - H[Q] (95% CI)", fontsize=10, loc="left", color=INK)
    a2.set_xlabel("difference in P's win rate between its owner and Q's owner", fontsize=9, color=INK2)
    style(a2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma-4-12b-it-Q4_K_M")
    ap.add_argument("--gen0", default="E02.3", help="stage-1 run under out/E02.3/<model>/")
    ap.add_argument("--h2h", default="E02.3_h2h", help="stage-2 run; '' to skip")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws and permutations")
    ap.add_argument("--out", type=Path, default=WORK / "out" / "analysis" / "E02.3")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    base = WORK / "out" / "E02.3" / args.model
    args.out.mkdir(parents=True, exist_ok=True)

    rows1 = score_pairs(load_calls(base / args.gen0), base / args.gen0 / "pairs.json")
    rows2 = score_pairs(load_calls(base / args.h2h), base / args.h2h / "pairs.json") if args.h2h else []
    with open(args.out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows1[0]))
        w.writeheader()
        w.writerows(rows1 + rows2)

    # ── stage 1
    S, V, seeds = gen0_arrays(rows1, "score")
    print(f"## Stage 1: final robots against generation 0 ({args.gen0})\n")
    print(f"{len(rows1)} judged pairs ({len(seeds)} seeds × {len(JUDGES)} judges × {len(POPS)} populations × "
          f"{S.shape[-1]} robots), {args.boot} bootstrap draws and permutations.\n")
    judge_table(rows1)

    p1, c1 = bootstrap([S], stage1, args.boot, rng)
    perm = permutation(S, args.boot, rng)
    W = p1["W"]
    print("### Win rate W[judge, population] against generation 0\n")
    table(["Judge"] + [p.replace("neutral_", "") for p in POPS],
          [[j] + [f"**{W[i, k]:.2f}**" if POPS[k] == j else f"{W[i, k]:.2f}" for k in range(len(POPS))]
           for i, j in enumerate(JUDGES)])

    print("### Selection visible to the judge (H3-1): VLM populations minus random\n")
    Wseed = S.mean(axis=3)  # seed, judge, population
    vlm = [POPS.index(p) for p in POPS if p != "random"]
    above = (Wseed[:, :, vlm].mean(2) > Wseed[:, :, POPS.index("random")]).sum(0)
    table(["Judge", "W on VLM pops", "W on random", "Difference [CI]", "Seeds above"],
          [[j, f"{W[i, vlm].mean():.2f}", f"{W[i, POPS.index('random')]:.2f}",
            f"{f(p1['vlm-random'][i])} {ci(c1['vlm-random'], i)}", f"{above[i]}/{len(seeds)}"]
           for i, j in enumerate(JUDGES)])

    print("### Own preference (H3-2, H3-3, H3-4)\n")
    print("D: own population against the other story judges on it. D_int: the same after removing each judge's "
          "general leniency. B: own population against the judge's ratings of the other story populations. "
          "Same / cross type: interaction on the partner's population and mean over the other types' populations. "
          "p: one-sided permutation p-value.\n")
    out = []
    for i, p in enumerate(STORIES):
        out.append([p, f"{f(p1['D'][i])} {ci(c1['D'], i)}", f"{perm['D'][i]:.3f}",
                    f"{f(p1['Dint'][i])} {ci(c1['Dint'], i)}", f"{perm['Dint'][i]:.3f}",
                    f"{f(p1['B'][i])} {ci(c1['B'], i)}", f(p1["same"][i]), f(p1["cross"][i])])
    out.append(["**pooled**", f"**{f(p1['D pooled'])}** {ci(c1['D pooled'])}", f"{perm['D pooled']:.3f}",
                f"**{f(p1['Dint pooled'])}** {ci(c1['Dint pooled'])}", f"{perm['Dint pooled']:.3f}",
                f"**{f(p1['B pooled'])}** {ci(c1['B pooled'])}",
                f"same − cross {f(p1['same-cross pooled'])} {ci(c1['same-cross pooled'])}", ""])
    table(["Persona", "D [CI]", "p", "D_int [CI]", "p", "B [CI]", "Same type", "Cross type"], out)

    print("### Lineage or taste (neutral)\n")
    table(["Measure", "Value [CI]"],
          [["neutral on neutral, minus the story judges on neutral", f"{f(p1['neutral own'])} {ci(c1['neutral own'])}"],
           ["neutral on ga1/ga2, minus the story judges on them", f"{f(p1['neutral ga'])} {ci(c1['neutral ga'])}"],
           ["neutral on neutral minus neutral on ga1/ga2", f"{f(p1['neutral own-ga'])} {ci(c1['neutral own-ga'])}"]])

    print("### Body size\n")
    pm, cm = bootstrap([S, V], size_model, min(args.boot, 1000), rng)
    table(["Own-population effect", "Value [CI]"],
          [["with judge and population effects", f"{f(pm['own'])} {ci(cm['own'])}"],
           ["plus each judge's slope on the voxel difference", f"{f(pm['own | size'])} {ci(cm['own | size'])}"],
           ["mean slope per 10 voxels (evolved minus generation 0)", f"{f(pm['size slope'])} {ci(cm['size slope'])}"]])

    print("### Soft score (answer-token probabilities)\n")
    Ssoft, _, _ = gen0_arrays(rows1, "soft")
    ps, cs = bootstrap([Ssoft], stage1, min(args.boot, 1000), rng)
    table(["Measure", "Hard score", "Soft score"],
          [[k, f"{f(p1[k])} {ci(c1[k])}", f"{f(ps[k])} {ci(cs[k])}"]
           for k in ("D pooled", "Dint pooled", "B pooled", "same-cross pooled")])
    plot_matrices(W, p1["I"], args.out / "stage1_matrices.png")

    # ── stage 2
    if rows2:
        A, ks = h2h_arrays(rows2, "score")
        print(f"## Stage 2: head to head ({args.h2h})\n")
        print(f"{len(rows2)} judged pairs, {len(seeds)} seeds × {A.shape[-1]} robot pairs per population pair.\n")
        judge_table(rows2)
        p2, c2 = bootstrap([A], lambda a: stage2(a, ks), args.boot, rng)
        at = {k: i for i, k in enumerate(ks)}
        pairs = list(dict.fromkeys((p, q) for p, q, _ in ks))
        out = []
        for i, (p, q) in enumerate(pairs):
            h = lambda j: f"{p2['H'][at[p, q, j]]:.2f}" if (p, q, j) in at else "–"
            c = f"{f(p2['contrast'][i])} {ci(c2['contrast'], i)}" + (" (null: H − 0.5)" if owner(p) == owner(q) else "")
            out.append([f"{p} vs {q}", h(owner(p)), h(owner(q)) if owner(q) != owner(p) else "–",
                        h("neutral") if "neutral" not in (owner(p), owner(q)) else "–", c])
        print("H: win rate of the first population's robots. Owner contrast > 0: each owner favours its own. "
              "Null rows: neutral on neutral against its noise references, H − 0.5 (expected 0).\n")
        table(["Pair (P vs Q)", "H by P's owner", "H by Q's owner", "H by neutral", "Owner contrast [CI]"], out)
        table(["Pooled owner contrast", "Value [CI]"],
              [["all pairs with two owners", f"{f(p2['contrast pooled'])} {ci(c2['contrast pooled'])}"],
               ["story vs neutral", f"{f(p2['contrast vs neutral'])} {ci(c2['contrast vs neutral'])}"],
               ["story vs story", f"{f(p2['contrast stories'])} {ci(c2['contrast stories'])}"]])
        plot_effects(p1, c1, pairs, p2, c2, args.out / "effects.png")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
