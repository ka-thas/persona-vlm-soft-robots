"""AROB paper: cross-evaluation matrices, own-population preference and displacement cosines, as vector PDFs.

    mise exec -- uv run python scripts/arob_fig_cross.py

Reads the 10-seed outputs in out/analysis/ (scores.csv of e02_cross_analyze.py, matrix_dinov3.csv of
displacement_vectors.py) and writes paper/arob/figures/. Needs no model and no call logs.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import e02_cross_analyze as e

WORK = Path(__file__).resolve().parents[1]
DATA, OUT = WORK / "out" / "analysis", WORK / "paper" / "arob" / "figures"
MM = 1 / 25.4
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#86b6ef", "#2a78d6", "#184f95"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
TERMS = {"adorably": dict(color="#2a78d6", marker="o", mfc="#2a78d6"),
         "naturally": dict(color="#eb6834", marker="D", mfc="white")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5})


def name(p):
    return {"neutral_ga1": "Neutral r1", "neutral_ga2": "Neutral r2"}.get(p, p.capitalize())


def load(term):
    rows = []
    with open(DATA / f"E02.3_{term}_10seeds" / "scores.csv") as fh:
        for r in csv.DictReader(fh):
            for k in ("seed", "index", "voxels_a", "voxels_b"):
                r[k] = int(r[k])
            r["score"] = float(r["score"])
            rows.append(r)
    return [r for r in rows if r["stage"] == "gen0"], [r for r in rows if r["stage"] != "gen0"]


def num(v, signed=False):
    if abs(v) < 0.005:
        return "0.00"
    return (f"{v:+.2f}" if signed else f"{v:.2f}").replace("-", "\u2212")


def cells(ax, M, cmap, lo, hi, dark, signed=False, size=7):
    ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    for (j, p), v in np.ndenumerate(M):
        if np.isfinite(v):
            ax.text(p, j, num(v, signed), ha="center", va="center", fontsize=size,
                    color="white" if dark(v) else e.INK)
    ax.tick_params(length=0, pad=2, labelsize=7.5)
    for s in ax.spines.values():
        s.set_visible(False)


def matrices(m):
    fig, (a, b) = plt.subplots(1, 2, figsize=(180 * MM, 62 * MM), gridspec_kw=dict(
        width_ratios=[12, 9], wspace=0.22, left=0.09, right=0.995, top=0.935, bottom=0.225))
    cells(a, m["W"], SEQ, 0.4, 0.85, lambda v: v > 0.6)
    for j, p in enumerate(e.JUDGES):
        a.add_patch(Rectangle((e.POPS.index(p) - 0.5, j - 0.5), 1, 1, fill=False, ec=e.INK, lw=1.2))
    a.set_xticks(range(12), [name(p) for p in e.POPS], rotation=40, ha="right", rotation_mode="anchor")
    a.set_yticks(range(9), [name(p) for p in e.JUDGES])
    lim = np.abs(m["I"]).max()
    cells(b, m["I"], DIV, -lim, lim, lambda v: abs(v) > 0.11, signed=True)
    for j in range(8):
        b.add_patch(Rectangle((j - 0.5, j - 0.5), 1, 1, fill=False, ec=e.INK, lw=1.2))
    b.set_xticks(range(8), [name(p) for p in e.STORIES], rotation=40, ha="right", rotation_mode="anchor")
    b.set_yticks(range(8), [name(p) for p in e.STORIES])
    for ax, t in ((a, "(a) win rate against generation 0"), (b, "(b) judge–population interaction")):
        ax.set_title(t, fontsize=8, loc="left", pad=3)
        ax.set_xlabel("population (generation 19)", fontsize=8, labelpad=1)
        ax.set_ylabel("judge", fontsize=8, labelpad=1)
    fig.savefig(OUT / "fig-matrices.pdf")
    plt.close(fig)


def own(res):
    fig, (a, b) = plt.subplots(1, 2, figsize=(180 * MM, 70 * MM), gridspec_kw=dict(
        width_ratios=[1, 1.25], wspace=0.42, left=0.085, right=0.995, top=0.94, bottom=0.12))
    for k, (term, (p1, c1, p2, c2, pairs)) in enumerate(res.items()):
        keep = [i for i, (p, q) in enumerate(pairs) if e.owner(p) != e.owner(q)]
        for ax, v, lo, hi, off in (
                (a, np.append(p1["Dint"], p1["Dint pooled"]), np.append(c1["Dint"][0], c1["Dint pooled"][0]),
                 np.append(c1["Dint"][1], c1["Dint pooled"][1]), 0.14),
                (b, np.append(p2["contrast"][keep], p2["contrast pooled"]),
                 np.append(c2["contrast"][0][keep], c2["contrast pooled"][0]),
                 np.append(c2["contrast"][1][keep], c2["contrast pooled"][1]), 0.2)):
            y = np.arange(len(v)) + (2 * k - 1) * off
            y[-1] += 0.4
            ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt=TERMS[term]["marker"], color=TERMS[term]["color"],
                        mfc=TERMS[term]["mfc"], ms=3.2, mew=0.8, lw=0.9, label=term)
    vs = [f"{name(p)} / {name(q)}" for p, q in (pairs[i] for i in keep)]
    for ax, labels, t in ((a, [name(p) for p in e.STORIES], "(a) stage 1: own-population preference $I_{jj}$"),
                          (b, vs, "(b) stage 2: owner contrast $C_{jk}$")):
        n = len(labels)
        ax.axvline(0, color="#8a8985", lw=0.6, zorder=0)
        ax.axhline(n - 0.3, color="#c9c8c2", lw=0.5)
        ax.set_yticks(list(range(n)) + [n + 0.4], labels + ["Pooled"])
        ax.set_ylim(n + 1, -0.7)
        ax.set_title(t, fontsize=8, loc="left", pad=3)
        ax.set_xlabel("difference in win rate", fontsize=8, labelpad=1)
        ax.tick_params(length=2, width=0.5, pad=2, labelsize=7.5)
        ax.tick_params(axis="y", length=0, labelsize=7.5 if ax is a else 7)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    leg = a.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.02, 0.36), handletextpad=0.2)
    for t in leg.get_texts():
        t.set_style("italic")
    fig.savefig(OUT / "fig-own.pdf")
    plt.close(fig)


def displacement():
    with open(DATA / "change" / "adorably" / "matrix_dinov3.csv") as fh:
        raw = list(csv.reader(fh))
    M = {(r[0], c): float(v) for r in raw[1:] for c, v in zip(raw[0][1:], r[1:])}
    order = e.STORIES + ["neutral", "neutral_ga1", "neutral_ga2", "random"]
    T = np.full((11, 11), np.nan)
    for i in range(1, 12):
        for k in range(i):
            T[i - 1, k] = M[order[i], order[k]]
    fig, ax = plt.subplots(figsize=(85 * MM, 60 * MM))
    fig.subplots_adjust(left=0.175, right=0.995, top=0.995, bottom=0.2)
    cells(ax, T, SEQ, -0.02, 0.6, lambda v: v > 0.275, size=7)
    for k in range(0, 8, 2):  # the two personas of a type
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec=e.INK, lw=1.2))
    ax.set_xticks(range(11), [name(p) for p in order[:-1]], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(11), [name(p) for p in order[1:]])
    fig.savefig(OUT / "fig-displacement.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for term in TERMS:
        rows1, rows2 = load(term)
        rng = np.random.default_rng(0)
        S, _, seeds = e.gen0_arrays(rows1, "score")
        A, ks = e.h2h_arrays(rows2, "score")
        p1, c1 = e.bootstrap([S], e.stage1, 2000, rng)
        p2, c2 = e.bootstrap([A], lambda x: e.stage2(x, ks), 2000, rng)
        res[term] = p1, c1, p2, c2, list(dict.fromkeys((p, q) for p, q, _ in ks))
        print(term, len(seeds), "seeds; own", round(float(p1["Dint pooled"]), 3), c1["Dint pooled"].round(3),
              "owner", round(float(p2["contrast pooled"]), 3), c2["contrast pooled"].round(3))
    matrices(res["adorably"][0])
    own(res)
    displacement()
