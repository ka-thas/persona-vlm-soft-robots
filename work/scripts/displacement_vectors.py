"""Displacement vectors: the direction in which each judge moved its population away from the shared generation 0.

Reiji's measure (lab meeting 2026-12-10). All runs of one seed start from the same generation 0, so the spread
in a UMAP is dominated by the starting population. Instead, per seed s and judge p:

    d(p, s) = centroid(final population of p, s) - centroid(generation 0 of s)

in the original space, and the cosine between the displacement vectors of two judges of the same seed, averaged over
seeds. Cosine, not Euclidean: with a shared origin the Euclidean distance is just that of the final centroids.

    .venv/bin/python scripts/displacement_vectors.py --term adorably --evolve out/evolve
    .venv/bin/python scripts/displacement_vectors.py --term adorably --spaces genotype      # no strips or models needed

Spaces: genotype (one-hot voxel type per cell, 49 x 5), clip-frames and dinov3 (embed_compare.py; needs the
strips robots/gen_000 of one run per seed and robots/gen_XXX of every run, and `uv run --group embed`).

Per space it prints the judge x judge matrix and these summaries:
    same type        the two personas of one type (child-3/child-4, ...)
    other type       personas of different types
    neutral reps     neutral, neutral_ga1, neutral_ga2: the same judge with other GA draws (noise reference)
    vs random        each VLM judge against random selection
    p (type)         exact permutation test of same type > other type over the 105 ways to pair up 8 personas
Residuals: d minus the mean displacement of the VLM judges of that seed. "consistency" is the mean cosine of one
judge's residuals across seed pairs; its p comes from shuffling judge labels within each seed.
Then the same with PCA fitted on all robots pooled (no whitening), for several k.

Writes matrix_<space>[_pcaK].csv and matrices.png to --out (default out/analysis/displacement/<term>).
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
if not (WORK / "scripts" / "e02_analyze.py").exists():
    WORK = Path.cwd()
sys.path.insert(0, str(WORK / "scripts"))

PERSONAS = ["child-3", "child-4", "adult-1", "adult-2", "artist-1", "artist-2", "engineer-3", "engineer-4"]
NEUTRAL = ["neutral", "neutral_ga1", "neutral_ga2"]
JUDGES = NEUTRAL + PERSONAS
CONDITIONS = ["random"] + JUDGES
SEEDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
PCA_K = [10, 20, 50]


def run_dir(evolve, term, cond, seed):
    if cond == "random":
        return evolve / f"E02.1_beautifully_random_s{seed}"
    persona, _, ga = cond.partition("_ga")
    return evolve / (f"E02.2_{term}_{persona}_s{seed}" + (f"_ga{ga}" if ga else ""))


def kind(c):
    return c.split("-")[0].split("_")[0]


# ── Robots per space ────────────────────────────────────────────────────────

def genotype_space(evolve, term, seeds, gen):
    """{(seed, cond or 'gen0'): (30, 245)} one-hot voxel types."""
    def onehot(path, g):
        rows = json.loads((path / "generations" / f"gen_{g:03d}.json").read_text())
        body = np.array([r["genotype"][0::2] for r in rows], dtype=int)
        return np.eye(5)[body].reshape(len(rows), -1)
    X = {}
    for s in seeds:
        X[(s, "gen0")] = onehot(run_dir(evolve, term, "neutral", s), 0)
        for c in CONDITIONS:
            X[(s, c)] = onehot(run_dir(evolve, term, c, s), gen)
    return X


def embedding_space(name, evolve, term, seeds, gen, out):
    from embed_compare import cached, load
    groups, robots = [], []
    for s in seeds:
        for key, path, g in [("gen0", run_dir(evolve, term, "neutral", s), 0),
                             *[(c, run_dir(evolve, term, c, s), gen) for c in CONDITIONS]]:
            rs = load(path, g)
            groups.append(((s, key), len(robots), len(robots) + len(rs)))
            robots += rs
    V = cached(name, robots, out)
    return {k: V[a:b] for k, a, b in groups}


# ── Measures ────────────────────────────────────────────────────────────────

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def displacement(X, seeds):
    return {s: {c: X[(s, c)].mean(0) - X[(s, "gen0")].mean(0) for c in CONDITIONS} for s in seeds}


def matrix(d, seeds):
    n = len(CONDITIONS)
    M = np.zeros((len(seeds), n, n))
    for k, s in enumerate(seeds):
        for i, a in enumerate(CONDITIONS):
            for j, b in enumerate(CONDITIONS):
                M[k, i, j] = cos(d[s][a], d[s][b])
    return M


def pair_mean(M, pairs):
    idx = {c: i for i, c in enumerate(CONDITIONS)}
    return float(np.mean([M[..., idx[a], idx[b]] for a, b in pairs]))


def pairings(items):
    """All ways to split items into unordered pairs (105 for 8)."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for i, other in enumerate(rest):
        for p in pairings(rest[:i] + rest[i + 1:]):
            yield [(first, other)] + p


def summaries(M):
    """M: (seeds, n, n). Means over seeds and pairs."""
    Mm = M.mean(0)
    same = [(a, b) for a, b in itertools.combinations(PERSONAS, 2) if kind(a) == kind(b)]
    other = [(a, b) for a, b in itertools.combinations(PERSONAS, 2) if kind(a) != kind(b)]
    gap = pair_mean(Mm, same) - pair_mean(Mm, other)
    all_pairs = list(itertools.combinations(PERSONAS, 2))
    null = []
    for pp in pairings(PERSONAS):
        s = {frozenset(p) for p in pp}
        null.append(pair_mean(Mm, [p for p in all_pairs if frozenset(p) in s])
                    - pair_mean(Mm, [p for p in all_pairs if frozenset(p) not in s]))
    return {
        "same type": pair_mean(Mm, same),
        "other type": pair_mean(Mm, other),
        "p (type)": float(np.mean(np.array(null) >= gap - 1e-12)),
        "neutral reps": pair_mean(Mm, list(itertools.combinations(NEUTRAL, 2))),
        "persona vs neutral": pair_mean(Mm, [(p, n) for p in PERSONAS for n in NEUTRAL]),
        "vs random": pair_mean(Mm, [(j, "random") for j in JUDGES]),
    }


def residual_consistency(d, seeds, rng, n_perm=2000):
    """Per judge: mean cosine of its residual direction across seed pairs; p from label shuffles within seeds."""
    R = np.array([[d[s][j] - np.mean([d[s][q] for q in JUDGES], 0) for j in JUDGES] for s in seeds])
    U = R / (np.linalg.norm(R, axis=-1, keepdims=True) + 1e-12)

    def consistency(U):
        C = np.einsum("sjd,tjd->jst", U, U)
        iu = np.triu_indices(len(seeds), 1)
        return C[:, iu[0], iu[1]].mean(1)

    obs = consistency(U)
    null = np.array([consistency(np.stack([u[rng.permutation(len(JUDGES))] for u in U])) for _ in range(n_perm)])
    per = {j: (obs[i], float(np.mean(null[:, i] >= obs[i]))) for i, j in enumerate(JUDGES)}
    persona_idx = [JUDGES.index(p) for p in PERSONAS]
    overall = obs[persona_idx].mean()
    p_all = float(np.mean(null[:, persona_idx].mean(1) >= overall))
    # type level: residual of p in seed s against residual of its type partner in other seeds
    iu = [(a, b) for a in range(len(seeds)) for b in range(len(seeds)) if a != b]
    partner = {p: q for p, q in itertools.combinations(PERSONAS, 2) if kind(p) == kind(q)}
    partner |= {q: p for p, q in partner.items()}
    type_cons = np.mean([U[a, JUDGES.index(p)] @ U[b, JUDGES.index(partner[p])] for p in PERSONAS for a, b in iu])
    return per, overall, p_all, float(type_cons)


def pca_project(X, k):
    keys = list(X)
    A = np.concatenate([X[key] for key in keys])
    mu = A.mean(0)
    _, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    P = Vt[:k].T
    out, i = {}, 0
    for key in keys:
        out[key] = (X[key] - mu) @ P
    return out, float(var[:k].sum())


# ── Output ──────────────────────────────────────────────────────────────────

def fmt(x):
    return f"{x:+.2f}"


def report(label, X, seeds, rng, out, store):
    d = displacement(X, seeds)
    M = matrix(d, seeds)
    sm = summaries(M)
    per, overall, p_all, type_cons = residual_consistency(d, seeds, rng)
    store[label] = M.mean(0)
    with open(out / f"matrix_{label}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", *CONDITIONS])
        for c, row in zip(CONDITIONS, M.mean(0)):
            w.writerow([c, *(f"{v:.4f}" for v in row)])
    sm |= {"residual consistency (personas)": overall, "p (residual)": p_all, "residual type partner": type_cons}
    return sm, per


def heatmaps(store, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(store)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    lab = [c.replace("_ga", " ga") for c in CONDITIONS]
    for ax, (name, M) in zip(axes[0], store.items()):
        off = M[~np.eye(len(M), dtype=bool)]
        lim = max(abs(off.min()), abs(off.max()))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=8)
        ax.set_yticks(range(len(lab)), lab, fontsize=8)
        for i in range(len(M)):
            for j in range(len(M)):
                if i != j:
                    ax.text(j, i, f"{M[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=5.5)
        ax.set_title(name, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / "matrices.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--term", required=True)
    ap.add_argument("--evolve", type=Path, default=WORK / "out" / "evolve")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--generation", type=int, default=19)
    ap.add_argument("--spaces", nargs="*", default=["genotype", "clip-frames", "dinov3"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or WORK / "out" / "analysis" / "displacement" / args.term
    out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in args.seeds if all(run_dir(args.evolve, args.term, c, s).exists() for c in CONDITIONS)]
    print(f"# Displacement vectors, {args.term}, generation {args.generation}, seeds {seeds}\n")

    rows, per_rows, store = [], [], {}
    for space in args.spaces:
        X = (genotype_space(args.evolve, args.term, seeds, args.generation) if space == "genotype"
             else embedding_space(space, args.evolve, args.term, seeds, args.generation, out))
        dim = next(iter(X.values())).shape[1]
        variants = [(space, X, f"{dim} dims")]
        for k in PCA_K:
            if k < dim:
                P, var = pca_project(X, k)
                variants.append((f"{space}_pca{k}", P, f"{var:.0%} var"))
        for label, Y, note in variants:
            sm, per = report(label, Y, seeds, np.random.default_rng(0), out, store)
            rows.append((label, note, sm))
            per_rows.append((label, per))

    keys = list(rows[0][2])
    print("| space | | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for label, note, sm in rows:
        print(f"| {label} | {note} | " + " | ".join(f"{sm[k]:.3f}" if k.startswith("p ") else fmt(sm[k])
                                                   for k in keys) + " |")
    print("\nResidual consistency per judge (mean cosine across seed pairs; p from label shuffles):\n")
    print("| space | " + " | ".join(JUDGES) + " |")
    print("|---|" + "---|" * len(JUDGES))
    for label, per in per_rows:
        print(f"| {label} | " + " | ".join(f"{per[j][0]:+.2f} ({per[j][1]:.2f})" for j in JUDGES) + " |")
    heatmaps({k: v for k, v in store.items() if "_pca" not in k}, out,
             f"{args.term}: cosine between displacement vectors, mean over {len(seeds)} seeds")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
