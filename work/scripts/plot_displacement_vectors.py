"""Arrow plot of the displacement vectors: every seed's generation 0 is moved to the origin, one arrow per judge.

    .venv/bin/python scripts/plot_displacement_vectors.py out/analysis/change/adorably --space dinov3

Needs emb_<space>.npz from displacement_vectors.py. Writes arrows_<space>.png next to it.
With --paper OUT.pdf it writes only the right panel, as an 80 mm wide vector figure without title or footer.

Left: the displacement itself, as unit vectors, so angles relate to the cosines in matrices.png. Right: the residuals, after
removing each seed's mean displacement over the VLM judges. Each panel is its own plane: the two main directions (SVD) of the
judges' mean vectors. The plane is fitted to the arrows it shows, so the matrices and p-values are the evidence, not
this picture. Ellipses are one bootstrap SD of the mean over seeds.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from displacement_vectors import CONDITIONS, JUDGES, kind  # noqa: E402

# one hue per type; the two individuals of a type are told apart by line style and label
HUES = {"child": "#eda100", "adult": "#4a3aa7", "artist": "#e87ba4", "engineer": "#008300", "neutral": "#2a78d6",
        "random": "#8a8985"}
INK, MUTED = "#0b0b0b", "#52514e"


def centroids(path):
    """({(seed, condition): final centroid}, {seed: generation-0 centroid}) from an embedding cache."""
    z = np.load(path)
    groups = {}
    for i, key in enumerate(z["keys"]):
        run, gen, _ = str(key).split("/")
        groups.setdefault((run, int(gen)), []).append(i)
    final, start = {}, {}
    for (run, gen), idx in groups.items():
        cond, seed, ga = re.fullmatch(r"E02\.\d_[a-z]+_(.+)_s(\d+)(_ga\d+)?", run).groups()
        c = z["vectors"][idx].astype(float).mean(0)
        if gen == 0:
            start[int(seed)] = c
        else:
            final[(int(seed), cond + (ga or ""))] = c
    return final, start


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def plane(V):
    """V (seeds, judges, dims) -> per-seed points in the plane of the judges' means, and what it keeps."""
    M = V.mean(0)
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    P = V @ Vt[:2].T
    flip = np.sign(P.mean((0, 1)))  # the sign of an SVD axis is arbitrary
    return P * np.where(flip == 0, 1, flip), (S[:2] ** 2).sum() / (S ** 2).sum()


def spread(ys, gap):
    """Push label heights apart until neighbours are at least `gap` apart."""
    ys = np.array(ys, float)
    for _ in range(500):
        order = np.argsort(ys)
        close = [(a, b) for a, b in zip(order, order[1:]) if ys[b] - ys[a] < gap - 1e-6]
        if not close:
            break
        for a, b in close:
            push = (gap - (ys[b] - ys[a])) / 2
            ys[a] -= push
            ys[b] += push
    return ys


def draw(ax, P, names, title, kept, rng, paper=False):
    from matplotlib.patches import Ellipse
    M = P.mean(0)
    n = len(P)
    boot = np.array([P[rng.integers(0, n, n)].mean(0) for _ in range(2000)])
    sd = boot.std(0)
    x0, y0 = np.minimum((M - 1.6 * sd).min(0), 0)
    x1, y1 = np.maximum((M + 1.6 * sd).max(0), 0)
    size = max(x1 - x0, y1 - y0)
    # paper: thinner marks and 7 pt text for a one-column figure
    lw, head, fs, gap = (1.0, 7, 7, 0.085) if paper else (2, 14, 9, 0.062)
    ax.axhline(0, color="#e4e3df", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#e4e3df", linewidth=0.8, zorder=0)
    for j, name in enumerate(names):
        col = HUES[kind(name)]
        val, vec = np.linalg.eigh(np.cov(boot[:, j].T))
        ax.add_patch(Ellipse(M[j], *(2 * np.sqrt(val)), angle=np.degrees(np.arctan2(vec[1, 0], vec[0, 0])),
                             facecolor=col, alpha=0.10, linewidth=0, zorder=1))
        second = name in ("child-4", "adult-2", "artist-2", "engineer-4")
        ax.plot([0, M[j, 0]], [0, M[j, 1]], color=col, linewidth=lw, linestyle=(0, (4, 2)) if second else "-", zorder=3)
        ax.annotate("", M[j], M[j] * 0.97, arrowprops=dict(arrowstyle="-|>", color=col, linewidth=lw,
                                                           mutation_scale=head, shrinkA=0, shrinkB=0), zorder=4)
    # labels in a column on each side, joined to their tip by a thin line
    for side in (-1, 1):
        idx = [j for j in range(len(names)) if (M[j, 0] >= 0) == (side > 0)]
        edge = x1 if side > 0 else x0
        heights = spread([M[j, 1] for j in idx], gap * size)
        y0, y1 = min([y0, *(heights - 0.03 * size)]), max([y1, *(heights + 0.03 * size)])
        for j, y in zip(idx, heights):
            ax.plot([M[j, 0], edge + side * 0.04 * size], [M[j, 1], y], color="#c9c8c2",
                    linewidth=0.5 if paper else 0.7, zorder=2)
            # paper: the neutral replicates are r1 and r2, as in the other figures
            label = re.sub(r"_ga(\d)", r" r\1", names[j]) if paper else names[j].replace("_ga", " ga")
            ax.text(edge + side * 0.05 * size, y, label, ha="left" if side > 0 else "right",
                    va="center", fontsize=fs, color=INK)
    ax.plot(0, 0, "o", color=INK, markersize=3.5 if paper else 6, zorder=5)
    ax.annotate("generation 0" if "shared" not in title else "shared displacement", (0, 0),
                (-8, -16) if paper else (-9, -7), textcoords="offset points", ha="right", va="top",
                fontsize=7 if paper else 8, color=MUTED)
    # paper: labels sit outside the axes, in the figure margins
    pad = 0.06 if paper else 0.27
    ax.set_xlim(x0 - pad * size, x1 + pad * size)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if paper:
        return
    ax.set_title(f"{title}\n", fontsize=11, loc="left", color=INK)
    ax.text(0, 1.015, f"this plane keeps {kept:.0%} of the mean arrows (squared length)", transform=ax.transAxes,
            fontsize=8, color=MUTED)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path, help="out/analysis/change/<term>")
    ap.add_argument("--space", default="dinov3", choices=["dinov3", "clip-frames"])
    ap.add_argument("--paper", type=Path, metavar="OUT.pdf", help="write only the residual panel, for the paper")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final, start = centroids(args.dir / f"emb_{args.space}.npz")
    seeds = sorted(start)
    D = np.array([[final[(s, c)] - start[s] for c in CONDITIONS] for s in seeds])
    judges = [CONDITIONS.index(j) for j in JUDGES]
    R = D[:, judges] - D[:, judges].mean(1, keepdims=True)

    U = unit(D)
    C = np.einsum("sid,sjd->ij", U, U) / len(seeds)
    i, j = CONDITIONS.index("child-3"), CONDITIONS.index("child-4")
    print(f"{len(seeds)} seeds; mean cosine child-3/child-4 {C[i, j]:+.2f} (check against matrix_{args.space}.csv)")

    if args.paper:
        mm = 1 / 25.4
        plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
        fig, ax = plt.subplots(figsize=(80 * mm, 60 * mm))
        P, kept = plane(unit(R))
        draw(ax, P, JUDGES, "shared", kept, np.random.default_rng(0), paper=True)
        # height follows the equal-aspect plot, so there is no empty band above and below
        (a, b), (c, d) = ax.get_xlim(), ax.get_ylim()
        h = 80 * 0.6 * (d - c) / (b - a) + 4
        fig.set_size_inches(80 * mm, h * mm)
        fig.subplots_adjust(0.2, 2 / h, 0.8, 1 - 2 / h)
        fig.savefig(args.paper, facecolor="white")
        print(f"{args.paper}; plane keeps {kept:.0%}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    rng = np.random.default_rng(0)
    for ax, V, names, title in [(axes[0], U, CONDITIONS, "Displacement from generation 0"),
                                (axes[1], unit(R), JUDGES, "What is left after removing the shared displacement")]:
        P, kept = plane(V)
        print(f"{title}: plane keeps {kept:.0%}; arrow lengths in the plane / in full space: "
              + ", ".join(f"{n} {np.linalg.norm(p):.2f}/{np.linalg.norm(v):.2f}"
                          for n, p, v in zip(names, P.mean(0), V.mean(0))))
        draw(ax, P, names, title, kept, rng)
    fig.text(0.01, 0.01, f"{args.dir.name}, {args.space}, mean over {len(seeds)} seeds. Long arrow: same direction in "
             "every seed. Shaded: one bootstrap SD over seeds. Dashed: second persona of a type.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    path = args.dir / f"arrows_{args.space}.png"
    fig.savefig(path, dpi=160, facecolor="white")
    print(path)


if __name__ == "__main__":
    main()
