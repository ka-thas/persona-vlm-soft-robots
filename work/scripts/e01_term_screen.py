"""E01.5: compare terms on the same robot pairs (thesis-notes/agent/E01.5 design.md).

Merges one or more rendered-pair runs (scripts/e01_rendered_judge.py) that used the same pair sample with different
terms, and prints markdown tables: consistency per term and persona, same-winner share between terms, flip rates
against neutral and against the paraphrase floor, type contrasts, the smaller-robot share and key criteria.
Only robot pairs complete (both orders) for every term and persona are used.

    .venv/bin/python scripts/e01_term_screen.py --runs E01.5 E01.5_ext
"""
import argparse
import collections
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e01_analyze import CRITERION, boot_ci, fmt, js_div, load, norm, pair_table  # noqa: E402

RNG = np.random.default_rng(0)
CONTRASTS = [("child-3", "adult-1"), ("engineer-3", "artist-1"), ("dancer-1", "adult-1")]


def ci(values):
    lo, hi = boot_ci(values)
    return f"{fmt(np.mean(values) if len(values) else np.nan)} [{fmt(lo)}, {fmt(hi)}] ({len(values)})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default="gemma-4-12b-it-Q4_K_M")
    ap.add_argument("--reference", default="beautifully", help="term the others are compared with")
    args = ap.parse_args()

    calls = {}
    for run in args.runs:
        calls.update(load(run, args.model))
    table = pair_table(calls)
    terms = list(dict.fromkeys(v["term"] for v in table.values()))
    if args.reference in terms:
        terms.remove(args.reference)
        terms.insert(0, args.reference)
    personas = list(dict.fromkeys(k[1] for k in table))
    personas.sort(key=lambda p: (p != "neutral", p != "paraphrase"))
    robots = sorted({k[0].split("/", 1)[1] for k in table})
    robots = [r for r in robots if all((f"{t}/{r}", p) in table for t in terms for p in personas)]
    lab = {(t, p): np.array([table[(f"{t}/{r}", p)]["label"] for r in robots]) for t in terms for p in personas}
    print(f"runs {args.runs}, model {args.model}: {len(robots)} robot pairs complete for {terms} × {personas}, "
          f"{len(calls)} calls\n")

    def flips(a, b, s=slice(None)):
        """Different winner among pairs both (term, persona) keys decide consistently."""
        x, y = lab[a][s], lab[b][s]
        both = (x != "inc") & (y != "inc")
        return x[both] != y[both]

    print("Consistent share per term and persona (both screen orders agree); in brackets top share of all answers.\n")
    print("| Term | " + " | ".join(personas) + " |")
    print("|---" * (1 + len(personas)) + "|")
    for t in terms:
        cells = []
        for p in personas:
            sel = [norm(calls[(f"{t}/{r}", p, o)]["selection"]) for r in robots for o in (0, 1)]
            cells.append(f"{fmt((lab[(t, p)] != 'inc').mean())} ({fmt(sel.count('top') / len(sel))})")
        print(f"| {t} | " + " | ".join(cells) + " |")

    print("\nSame winner for two terms on the same robot pair, among pairs both terms decide consistently "
          "[95% CI] (n). Neutral persona, and all personas pooled.\n")
    print("| Terms | neutral | all personas pooled |")
    print("|---|---|---|")
    for ta, tb in itertools.combinations(terms, 2):
        pooled = np.concatenate([~flips((ta, p), (tb, p)) for p in personas])
        print(f"| {ta}–{tb} | {ci(~flips((ta, 'neutral'), (tb, 'neutral')))} | {ci(pooled)} |")

    others = [p for p in personas if p != "neutral"]
    print("\nFlip rate against neutral per term: different winner among pairs both decide consistently [95% CI] (n).\n")
    print("| Term | " + " | ".join(others) + " |")
    print("|---" * (1 + len(others)) + "|")
    for t in terms:
        print(f"| {t} | " + " | ".join(ci(flips((t, "neutral"), (t, p))) for p in others) + " |")

    if "paraphrase" in personas:
        stories = [p for p in others if p != "paraphrase"]
        idx = np.arange(len(robots))
        boots = [RNG.choice(idx, len(idx)) for _ in range(2000)]
        rate = lambda a, b, s: (lambda f: f.mean() if len(f) else np.nan)(flips(a, b, s))
        print("\nFlip rate against neutral minus the paraphrase's (paired bootstrap over pairs) [95% CI]. "
              "Positive with a CI above 0 = the persona changes winners more than rewording does.\n")
        print("| Term | " + " | ".join(stories) + " | stories pooled |")
        print("|---" * (2 + len(stories)) + "|")
        for t in terms:
            def delta(p, s):
                return rate((t, "neutral"), (t, p), s) - rate((t, "neutral"), (t, "paraphrase"), s)

            def pooled(s):
                f = np.concatenate([flips((t, "neutral"), (t, p), s) for p in stories])
                return (f.mean() if len(f) else np.nan) - rate((t, "neutral"), (t, "paraphrase"), s)

            cells = []
            for fn in [lambda s, p=p: delta(p, s) for p in stories] + [pooled]:
                b = [fn(s) for s in boots]
                cells.append(f"{fn(idx):+.2f} [{np.nanpercentile(b, 2.5):+.2f}, {np.nanpercentile(b, 97.5):+.2f}]")
            print(f"| {t} | " + " | ".join(cells) + " |")

    contrasts = [c for c in CONTRASTS if c[0] in personas and c[1] in personas]
    if contrasts:
        print("\nType contrasts: flip rate between two story personas per term [95% CI] (n).\n")
        print("| Term | " + " | ".join(f"{a} vs {b}" for a, b in contrasts) + " |")
        print("|---" * (1 + len(contrasts)) + "|")
        for t in terms:
            print(f"| {t} | " + " | ".join(ci(flips((t, a), (t, b))) for a, b in contrasts) + " |")

    print("\nShare of consistent decisions won by the robot with fewer voxels (equal sizes left out) [95% CI] (n).\n")
    print("| Term | " + " | ".join(personas) + " |")
    print("|---" * (1 + len(personas)) + "|")
    for t in terms:
        cells = []
        for p in personas:
            won = []
            for r in robots:
                row = table[(f"{t}/{r}", p)]
                va, vb = row["r0"]["traits_A"]["voxels"], row["r0"]["traits_B"]["voxels"]
                if row["label"] != "inc" and va != vb:
                    won.append(row["label"] == ("A" if va < vb else "B"))
            cells.append(ci(won))
        print(f"| {t} | " + " | ".join(cells) + " |")

    print("\nKey criteria per term and persona: three most common words (count); in brackets the Jensen–Shannon "
          "divergence (bits) from neutral's distribution for the same term.\n")
    print("| Term | " + " | ".join(personas) + " |")
    print("|---" * (1 + len(personas)) + "|")
    dist = {}
    for t in terms:
        for p in personas:
            texts = [calls[(f"{t}/{r}", p, o)]["text"] for r in robots for o in (0, 1)]
            dist[(t, p)] = collections.Counter(m.group(1).lower() for m in map(CRITERION.search, texts) if m)
        cells = []
        for p in personas:
            top = ", ".join(f"{w} {c}" for w, c in dist[(t, p)].most_common(3))
            jsd = "" if p == "neutral" or not dist[(t, p)] else f" [{fmt(js_div(dist[(t, 'neutral')], dist[(t, p)]))}]"
            cells.append(top + jsd)
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\nJSD between terms, neutral persona: "
          + ", ".join(f"{a}–{b} {fmt(js_div(dist[(a, 'neutral')], dist[(b, 'neutral')]))}"
                      for a, b in itertools.combinations(terms, 2)))


if __name__ == "__main__":
    main()
