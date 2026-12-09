"""Compare two E01 runs of the same pairs, e.g. two models (E01.4) or one model on two machines.
e01_analyze.py compares conditions within one run directory; this compares one condition across two.

Each side is <model>/<run>[/<persona>] under out/E01/ (persona defaults to neutral). Only pairs that both sides judged in
both screen orders are used. Robot A of a pair is the top robot of the order-0 image, as in e01_analyze.py.

    mise exec -- uv run python scripts/e01_compare_models.py gemma-4-31B-it-Q4_K_M/E01.4 gemma-4-12b-it-Q4_K_M/E01.4
"""
import argparse

import numpy as np

from e01_analyze import RNG, boot_ci, cohen_kappa, fmt, load, norm, pair_table, traits


def side(spec):
    model, run, *rest = spec.split("/")
    persona = rest[0] if rest else "neutral"
    calls = {k: r for k, r in load(run, model).items() if k[1] == persona}
    return {q: row for (q, p), row in pair_table(calls).items()}, calls


def smaller_wins(rows):
    """Share of consistent decisions won by the robot with fewer voxels (equal sizes left out)."""
    won = []
    for row in rows:
        va, vb = traits(row["r0"], "A")["voxels"], traits(row["r0"], "B")["voxels"]
        if row["label"] != "inc" and va != vb:
            won.append(row["label"] == ("A" if va < vb else "B"))
    return won


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    (ta, ca), (tb, cb) = side(args.a), side(args.b)
    pairs = sorted(set(ta) & set(tb))
    terms = sorted({ta[q]["term"] for q in pairs})
    print(f"A = {args.a}, B = {args.b}: {len(pairs)} pairs judged by both\n")

    # --- per side
    print("| Side | Term | Top share | Consistent [95% CI] | top/top | bottom/bottom | Decisive | Out tokens | s/call |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, t, c in (("A", ta, ca), ("B", tb, cb)):
        for term in terms + [None]:
            qs = [q for q in pairs if term is None or t[q]["term"] == term]
            recs = [r for (q, _, _), r in c.items() if q in set(qs)]
            sel = [norm(r["selection"]) for r in recs]
            lab = [t[q]["label"] != "inc" for q in qs]
            ps = [r["p_top"] / (r["p_top"] + r["p_bottom"]) for r in recs if r["p_top"] is not None and r["p_top"] + r["p_bottom"] > 0]
            lo, hi = boot_ci(lab)
            print(f"| {name} | {term or 'all'} | {fmt(sel.count('top') / len(sel))} | {fmt(np.mean(lab))} [{fmt(lo)}, {fmt(hi)}] "
                  f"| {sum(t[q]['kind'] == 'tt' for q in qs)} | {sum(t[q]['kind'] == 'bb' for q in qs)} "
                  f"| {fmt(np.mean([x < .05 or x > .95 for x in ps]))} "
                  f"| {np.median([r['usage']['completion_tokens'] for r in recs]):.0f} | {np.mean([r['seconds'] for r in recs]):.1f} |")

    # --- paired differences
    la = np.array([ta[q]["label"] for q in pairs])
    lb = np.array([tb[q]["label"] for q in pairs])
    idx = np.arange(len(pairs))
    boots = [RNG.choice(idx, len(idx)) for _ in range(2000)]
    cons = lambda s: (la[s] != "inc").mean() - (lb[s] != "inc").mean()
    both = (la != "inc") & (lb != "inc")
    flip = lambda s: (la[s][both[s]] != lb[s][both[s]]).mean() if both[s].any() else np.nan
    c, f = [cons(s) for s in boots], [flip(s) for s in boots]
    k = [cohen_kappa(list(la[s]), list(lb[s])) for s in boots[:1000]]
    dp = [abs(ta[q]["pA"] - tb[q]["pA"]) for q in pairs if ta[q]["pA"] is not None and tb[q]["pA"] is not None]
    print("\nPaired over pairs [95% bootstrap CI]. Flip = different winner among pairs both decide consistently; "
          "κ on the A/B/inc labels.\n")
    print("| Consistency Δ (A − B) | Both consistent | Flip rate | Cohen's κ | Same label | Mean abs Δ p(A) |")
    print("|---|---|---|---|---|---|")
    print(f"| {cons(idx):+.3f} [{np.percentile(c, 2.5):+.3f}, {np.percentile(c, 97.5):+.3f}] | {both.sum()} "
          f"| {fmt(flip(idx), 3)} [{fmt(np.nanpercentile(f, 2.5), 3)}, {fmt(np.nanpercentile(f, 97.5), 3)}] "
          f"| {fmt(cohen_kappa(list(la), list(lb)))} [{fmt(np.nanpercentile(k, 2.5))}, {fmt(np.nanpercentile(k, 97.5))}] "
          f"| {fmt((la == lb).mean())} | {fmt(np.mean(dp))} |")

    # --- where the labels move
    print("\nLabel transitions (rows A, columns B; kind = order-0 + order-1 selection, t/b).\n")
    kinds = ["tb", "bt", "tt", "bb"]
    print("| A \\ B | " + " | ".join(kinds) + " |")
    print("|---" * (1 + len(kinds)) + "|")
    for x in kinds:
        print(f"| {x} | " + " | ".join(str(sum(ta[q]["kind"] == x and tb[q]["kind"] == y for q in pairs)) for y in kinds) + " |")

    # --- size preference
    print("\nShare of consistent decisions won by the robot with fewer voxels [95% CI] (n).\n")
    print("| Pairs | A | B |")
    print("|---|---|---|")
    groups = {"all": pairs,
              "both consistent": [q for q in pairs if ta[q]["label"] != "inc" and tb[q]["label"] != "inc"],
              "A consistent, B inconsistent": [q for q in pairs if ta[q]["label"] != "inc" and tb[q]["label"] == "inc"],
              "B consistent, A inconsistent": [q for q in pairs if tb[q]["label"] != "inc" and ta[q]["label"] == "inc"]}
    for g, qs in groups.items():
        cells = []
        for t in (ta, tb):
            won = smaller_wins([t[q] for q in qs])
            lo, hi = boot_ci(won)
            cells.append(f"{fmt(np.mean(won) if won else np.nan)} [{fmt(lo)}, {fmt(hi)}] ({len(won)})")
        print(f"| {g} | " + " | ".join(cells) + " |")

    # --- same robot pair for both terms
    robots = {}
    for q in pairs:
        robots.setdefault(q.split("/", 1)[1], {})[ta[q]["term"]] = q
    shared = [r for r in robots.values() if len(r) == len(terms) == 2]
    if shared:
        print(f"\nSame robot pair judged for {terms[0]} and {terms[1]}: same winner among pairs both terms decide "
              "consistently [95% CI].\n")
        print("| Side | Both consistent | Same winner |")
        print("|---|---|---|")
        for name, t in (("A", ta), ("B", tb)):
            same = [t[r[terms[0]]]["label"] == t[r[terms[1]]]["label"] for r in shared
                    if t[r[terms[0]]]["label"] != "inc" and t[r[terms[1]]]["label"] != "inc"]
            lo, hi = boot_ci(same)
            print(f"| {name} | {len(same)} | {fmt(np.mean(same) if same else np.nan)} [{fmt(lo)}, {fmt(hi)}] |")


if __name__ == "__main__":
    main()
