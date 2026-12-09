"""Founder takeover in Miyazaki's archive, for comparison with our GA runs (scripts/e02_analyze.py).

For every run (term × seed, RANDOM included): which generation-0 robot's lineage takes over, when, and how the
voxel counts change between that founder and the last generation. The lineage is not archived, so a robot's founder
is its nearest generation-0 robot (Hamming over the 49 voxel-type genes).

    mise exec -- uv run python scripts/archive_founders.py [--archive ../miyazaki]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TERMS = ["dynamically", "weirdly", "adorably", "solemnly", "motionlessly", "RANDOM"]
SEEDS = [100, 200, 300, 400, 500]
COUNTS = {"voxels": (1, 2, 3, 4), "rigid": (1,), "soft": (2,), "actuators": (3, 4)}


def generations(archive, term, seed):
    base = archive / f"ADVERB_{term}_SEED_{seed}_results" / f"ADVERB_{term}_SEED_{seed}_genotype"
    n = len(list(base.glob("*_generation*.json")))
    return [np.array([r["genotype"][0::2] for r in json.load(open(base / f"ADVERB_{term}_SEED_{seed}_generation{k}.json"))])
            for k in range(n)]


def nearest(g0, pop):
    return (pop[:, None, :] != g0[None, :, :]).sum(-1).argmin(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, default=REPO / "miyazaki")
    args = ap.parse_args()

    print("| Term | Seed | Founder (gen-0 id) | Nearest to it, last gen | Mean distance to it | Takeover (≥ half) |")
    print("|---|---|---|---|---|---|")
    change = collections.defaultdict(list)
    for term in TERMS:
        for seed in SEEDS:
            gens = generations(args.archive, term, seed)
            near = nearest(gens[0], gens[-1])
            f, n = collections.Counter(near.tolist()).most_common(1)[0]
            dist = (gens[-1][near == f] != gens[0][f]).sum(-1).mean()
            first = next((g for g, p in enumerate(gens) if (nearest(gens[0], p) == f).sum() >= len(p) / 2), None)
            print(f"| {term} | {seed} | {f} | {n}/{len(near)} | {dist:.1f} | {first} |")
            change[term].append({k: (np.isin(gens[0][f], v).sum(), np.isin(gens[-1], v).sum(-1).mean(),
                                     np.isin(gens[0], v).sum(-1).mean()) for k, v in COUNTS.items()})

    print("\nVoxel counts per term, mean over seeds: founder → last generation (mean change, seeds changing in that "
          "direction); the generation-0 population mean in brackets.\n")
    print("| Term | " + " | ".join(COUNTS) + " |")
    print("|---" * (1 + len(COUNTS)) + "|")
    for term, runs in change.items():
        cells = []
        for k in COUNTS:
            f, last, g0 = (np.mean([r[k][i] for r in runs]) for i in range(3))
            d = [r[k][1] - r[k][0] for r in runs]
            same = sum(x > 0 for x in d) if np.mean(d) > 0 else sum(x < 0 for x in d)
            cells.append(f"{f:.1f} → {last:.1f} ({np.mean(d):+.1f}, {same}/{len(d)}) [{g0:.1f}]")
        print(f"| {term} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
