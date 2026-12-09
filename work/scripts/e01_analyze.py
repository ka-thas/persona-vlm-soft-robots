"""Measures for E01 (thesis-notes/agent/E01 Persona judge study.md) from out/E01/<model>/<run>/calls.jsonl.
Works for the archive runs (e01_persona_judge.py) and the rendered-pair runs (e01_rendered_judge.py).

Robot A of a pair is the top robot of the order-0 image. Per pair and condition the winner is "A" or "B" when the two
screen orders agree, else "inc". Prints markdown tables for the note.

    mise exec -- uv run python scripts/e01_analyze.py --run E01.2
"""
import argparse
import collections
import json
import re
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "miyazaki"
OUT = REPO / "work" / "out" / "E01"
TERMS = ["adorably", "weirdly", "solemnly", "dynamically", "motionlessly"]
ORDER = ["neutral", "paraphrase", "child", "engineer"]
# the child persona often writes "My key word is: **Stretching**" instead of "Key Criterion:", and the life-story
# personas "My key criterion is **deformation**." without a colon
CRITERION = re.compile(r"Key (?:Criterion|word)[^:\n]*?(?::|\bis\b)[\s*_\"']*([A-Za-z][A-Za-z-]*)", re.I)
# crude manipulation check for the child persona
CHILDISH = re.compile(r"\b(cool|fun|funny|silly|giggl\w*|wiggl\w*|bouncy|cute|yay|wow|toy|cartoon|play-?dough|cookie|jelly|mom|dad)\b", re.I)
FIRST_PERSON = re.compile(r"\bI\b")
RNG = np.random.default_rng(0)


def load(run, model):
    log = OUT / model / run / "calls.jsonl"
    calls = {}
    for r in map(json.loads, open(log)):
        if "error" not in r:
            calls[(r["pair"], r["persona"], r["order"])] = r
    return calls


def norm(s):
    return (s or "").strip().strip('"*').lower()


def p_top(r):
    if r["p_top"] is None or r["p_top"] + r["p_bottom"] == 0:
        return None
    return r["p_top"] / (r["p_top"] + r["p_bottom"])


def pair_table(calls):
    """{(pair, persona): dict(label, pA, term, info)} for pairs with both orders."""
    out = {}
    for (pair, persona, order), r0 in calls.items():
        if order != 0 or (pair, persona, 1) not in calls:
            continue
        r1 = calls[(pair, persona, 1)]
        s0, s1 = norm(r0["selection"]), norm(r1["selection"])
        label = "A" if (s0, s1) == ("top", "bottom") else "B" if (s0, s1) == ("bottom", "top") else "inc"
        p0, p1 = p_top(r0), p_top(r1)
        pa = None if p0 is None or p1 is None else 0.5 * (p0 + (1 - p1))
        out[(pair, persona)] = {"label": label, "kind": s0[:1] + s1[:1], "pA": pa, "term": r0["term"], "r0": r0}
    return out


def boot_ci(values, stat=np.mean, n=2000):
    values = np.asarray(values, float)
    if len(values) == 0:
        return (np.nan, np.nan)
    bs = [stat(values[RNG.integers(0, len(values), len(values))]) for _ in range(n)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def cohen_kappa(a, b, cats=("A", "B", "inc")):
    n = len(a)
    if n == 0:
        return np.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def fleiss_kappa(rows, cats=("A", "B", "inc")):
    """rows: list of label lists, one list per item (same number of raters)."""
    m = np.array([[row.count(c) for c in cats] for row in rows], float)
    n_r = m.sum(1)[0]
    p_j = m.sum(0) / m.sum()
    p_i = ((m ** 2).sum(1) - n_r) / (n_r * (n_r - 1))
    pbar, pe = p_i.mean(), (p_j ** 2).sum()
    return (pbar - pe) / (1 - pe)


@lru_cache(maxsize=None)
def genotypes(exp, gen):
    return json.load(open(ARCHIVE / f"{exp}_results/{exp}_genotype/{exp}_generation{gen}.json"))


def traits(r, which):
    """Morphology of robot A ("A") or B of the pair in record r."""
    if f"traits_{which}" in r:  # E01.3 (e01_rendered_judge.py) stores them; archived runs look them up
        return r[f"traits_{which}"]
    exp = f"ADVERB_{r['term']}_SEED_{r['run_seed']}"
    rid = r["id_top0"] if which == "A" else r["id_bottom0"]
    types = genotypes(exp, r["generation"])[rid]["genotype"][0::2]
    n = sum(t != 0 for t in types)
    return {"voxels": n, "rigid": types.count(1) / n, "soft": types.count(2) / n,
            "actuator": (types.count(3) + types.count(4)) / n}


def js_div(c1, c2):
    """Jensen–Shannon divergence in bits between two word Counters."""
    words = sorted(set(c1) | set(c2))
    p = np.array([c1[w] for w in words], float); p /= p.sum()
    q = np.array([c2[w] for w in words], float); q /= q.sum()
    m = (p + q) / 2
    kl = lambda a, b: np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0]))
    return (kl(p, m) + kl(q, m)) / 2


def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="gemma-4-12b-it-Q4_K_M")
    args = ap.parse_args()
    calls = load(args.run, args.model)
    table = pair_table(calls)
    present = {k[1] for k in table}
    personas = [p for p in ORDER if p in present] + sorted(present - set(ORDER))
    pairs = sorted({k[0] for k in table if all((k[0], p) in table for p in personas)})
    terms = [t for t in TERMS if any(table[(p, personas[0])]["term"] == t for p in pairs)]
    print(f"run {args.run}, model {args.model}: {len(pairs)} pairs complete in all of {personas}, {len(calls)} calls\n")

    # --- per condition
    print("| Condition | Parsed | Top share | Consistent | top/top | bottom/bottom | Decisive | Out tokens | s/call |")
    print("|---|---|---|---|---|---|---|---|---|")
    for p in personas:
        recs = [calls[(q, p, o)] for q in pairs for o in (0, 1)]
        sel = [norm(r["selection"]) for r in recs]
        labs = [table[(q, p)] for q in pairs]
        ps = [x for x in map(p_top, recs) if x is not None]
        lo, hi = boot_ci([t["label"] != "inc" for t in labs])
        print(f"| {p} | {sum(s in ('top', 'bottom') for s in sel)}/{len(sel)} | {fmt(sel.count('top') / len(sel))} "
              f"| {fmt(np.mean([t['label'] != 'inc' for t in labs]))} [{fmt(lo)}, {fmt(hi)}] "
              f"| {sum(t['kind'] == 'tt' for t in labs)} | {sum(t['kind'] == 'bb' for t in labs)} "
              f"| {fmt(np.mean([x < .05 or x > .95 for x in ps]))} "
              f"| {statistics.median(r['usage']['completion_tokens'] for r in recs):.0f} "
              f"| {statistics.mean(r['seconds'] for r in recs):.1f} |")

    # --- agreement between conditions
    print("\nAgreement between conditions. Flip = different winner, among pairs both decide consistently. κ on the A/B/inc labels.\n")
    print("| Conditions | Both consistent | Flip rate [95% CI] | Cohen's κ [95% CI] | Mean abs Δ p(A) |")
    print("|---|---|---|---|---|")
    for i, a in enumerate(personas):
        for b in personas[i + 1:]:
            la = [table[(q, a)]["label"] for q in pairs]
            lb = [table[(q, b)]["label"] for q in pairs]
            both = [(x, y) for x, y in zip(la, lb) if x != "inc" and y != "inc"]
            flips = [x != y for x, y in both]
            lo, hi = boot_ci(flips)
            idx = np.arange(len(la))
            ks = [cohen_kappa([la[j] for j in s], [lb[j] for j in s]) for s in (RNG.choice(idx, len(idx)) for _ in range(1000))]
            dp = [abs(table[(q, a)]["pA"] - table[(q, b)]["pA"]) for q in pairs
                  if table[(q, a)]["pA"] is not None and table[(q, b)]["pA"] is not None]
            print(f"| {a}–{b} | {len(both)} | {fmt(np.mean(flips) if flips else np.nan)} [{fmt(lo)}, {fmt(hi)}] "
                  f"| {fmt(cohen_kappa(la, lb))} [{fmt(np.nanpercentile(ks, 2.5))}, {fmt(np.nanpercentile(ks, 97.5))}] "
                  f"| {fmt(np.mean(dp))} |")
    print(f"\nFleiss' κ over {personas}: {fmt(fleiss_kappa([[table[(q, p)]['label'] for p in personas] for q in pairs]))}")

    # --- per term: consistency and flip rate against neutral
    if len(terms) > 1:
        others = [p for p in personas if p != "neutral"]
        print("\nPer term: consistent share per condition; flip rate against neutral (n both consistent).\n")
        print("| Term | " + " | ".join(f"{p} consistent" for p in personas) + " | " + " | ".join(f"{p} flip" for p in others) + " |")
        print("|---" * (1 + len(personas) + len(others)) + "|")
        for t in terms:
            qs = [q for q in pairs if table[(q, "neutral")]["term"] == t]
            cons = [fmt(np.mean([table[(q, p)]["label"] != "inc" for q in qs])) for p in personas]
            fl = []
            for p in others:
                both = [(table[(q, 'neutral')]["label"], table[(q, p)]["label"]) for q in qs]
                both = [(x, y) for x, y in both if x != "inc" and y != "inc"]
                fl.append(f"{fmt(np.mean([x != y for x, y in both]) if both else np.nan)} ({len(both)})")
            print(f"| {t} ({len(qs)}) | " + " | ".join(cons) + " | " + " | ".join(fl) + " |")

    # --- key criterion and style
    print("\nKey criterion words (top 6, with counts) and style per condition.\n")
    print("| Condition | Key criteria | Criterion found | Replies with child words | '!' per reply | 'I ' per reply |")
    print("|---|---|---|---|---|---|")
    for p in personas:
        texts = [calls[(q, p, o)]["text"] for q in pairs for o in (0, 1)]
        crit = [m.group(1).lower() for m in (CRITERION.search(t) for t in texts) if m]
        top = ", ".join(f"{w} {c}" for w, c in collections.Counter(crit).most_common(6))
        print(f"| {p} | {top} | {len(crit)}/{len(texts)} | {fmt(np.mean([bool(CHILDISH.search(t)) for t in texts]))} "
              f"| {fmt(np.mean([t.count('!') for t in texts]))} | {fmt(np.mean([len(FIRST_PERSON.findall(t)) for t in texts]))} |")

    # --- persona effect beyond the paraphrase noise floor
    if "paraphrase" in personas:
        print("\nκ against neutral, minus the paraphrase's κ against neutral (paired bootstrap over pairs). "
              "Negative = the persona changes the labels more than rewording does.\n")
        print("| Condition | κ vs neutral | Δκ vs paraphrase floor [95% CI] |")
        print("|---|---|---|")
        lab = {p: [table[(q, p)]["label"] for q in pairs] for p in personas}
        idx = np.arange(len(pairs))
        boots = [RNG.choice(idx, len(idx)) for _ in range(2000)]
        for p in personas:
            if p in ("neutral", "paraphrase"):
                continue
            def dk(s):
                sub = lambda x: [lab[x][j] for j in s]
                return cohen_kappa(sub("neutral"), sub(p)) - cohen_kappa(sub("neutral"), sub("paraphrase"))
            ds = [dk(s) for s in boots]
            print(f"| {p} | {fmt(cohen_kappa(lab['neutral'], lab[p]))} | {fmt(dk(idx))} "
                  f"[{fmt(np.percentile(ds, 2.5))}, {fmt(np.percentile(ds, 97.5))}] |")

    # --- flip rate and consistency against the paraphrase floor, paired over the same pairs
    if "paraphrase" in personas:
        print("\nPaired bootstrap over pairs: flip rate against neutral minus the paraphrase's flip rate against neutral, "
              "and consistent share minus neutral's. Positive flip Δ = the condition changes winners more than rewording "
              "does.\n")
        print("| Condition | Flip Δ vs paraphrase floor [95% CI] | Consistency Δ vs neutral [95% CI] |")
        print("|---|---|---|")
        lab = {p: np.array([table[(q, p)]["label"] for q in pairs]) for p in personas}
        idx = np.arange(len(pairs))
        boots = [RNG.choice(idx, len(idx)) for _ in range(2000)]

        def flip(a, b, s):
            x, y = lab[a][s], lab[b][s]
            both = (x != "inc") & (y != "inc")
            return (x[both] != y[both]).mean() if both.any() else np.nan

        cons = lambda p, s: (lab[p][s] != "inc").mean()
        for p in personas:
            if p == "neutral":
                continue
            fd = lambda s: flip("neutral", p, s) - flip("neutral", "paraphrase", s)
            cd = lambda s: cons(p, s) - cons("neutral", s)
            f = [fd(s) for s in boots]
            c = [cd(s) for s in boots]
            fcell = "–" if p == "paraphrase" else \
                f"{fd(idx):+.3f} [{np.nanpercentile(f, 2.5):+.3f}, {np.nanpercentile(f, 97.5):+.3f}]"
            print(f"| {p} | {fcell} | {cd(idx):+.3f} [{np.percentile(c, 2.5):+.3f}, {np.percentile(c, 97.5):+.3f}] |")

    # --- the same robot pair judged for different terms (rendered runs use the same robot pairs for every term)
    robots = collections.defaultdict(dict)
    for q in pairs:
        if "/" in q:
            robots[q.split("/", 1)[1]][table[(q, personas[0])]["term"]] = q
    shared = [r for r in robots.values() if len(r) > 1]
    if shared:
        ta, tb = [t for t in terms if all(t in r for r in shared)][:2]
        print(f"\nSame robot pair judged for {ta} and {tb} ({len(shared)} pairs): share of pairs with the same winner, "
              "among pairs both terms decide consistently [95% CI].\n")
        print("| Condition | Both consistent | Same winner [95% CI] |")
        print("|---|---|---|")
        for p in personas:
            same = [table[(r[ta], p)]["label"] == table[(r[tb], p)]["label"] for r in shared
                    if table[(r[ta], p)]["label"] != "inc" and table[(r[tb], p)]["label"] != "inc"]
            lo, hi = boot_ci(same)
            print(f"| {p} | {len(same)} | {fmt(np.mean(same) if same else np.nan)} [{fmt(lo)}, {fmt(hi)}] |")

    # --- does the smaller robot win?
    print("\nShare of consistent decisions won by the robot with fewer voxels (pairs of equal size left out) [95% CI].\n")
    print("| Condition | " + " | ".join(terms) + " | all |")
    print("|---" * (2 + len(terms)) + "|")
    for p in personas:
        cells = []
        for t in terms + [None]:
            won = []
            for q in pairs:
                row = table[(q, p)]
                va, vb = traits(row["r0"], "A")["voxels"], traits(row["r0"], "B")["voxels"]
                if row["label"] != "inc" and va != vb and (t is None or row["term"] == t):
                    won.append(row["label"] == ("A" if va < vb else "B"))
            lo, hi = boot_ci(won)
            cells.append(f"{fmt(np.mean(won) if won else np.nan)} [{fmt(lo)}, {fmt(hi)}] ({len(won)})")
        print(f"| {p} | " + " | ".join(cells) + " |")

    # --- key criteria per term, against neutral
    print("\nKey criteria per term: Jensen–Shannon divergence (bits) of each condition's criterion distribution from neutral's, "
          "and its three most common words.\n")
    print("| Term | " + " | ".join(f"{p} JSD" for p in personas if p != "neutral") + " | " + " | ".join(f"{p} top 3" for p in personas) + " |")
    print("|---" * (1 + 2 * len(personas) - 1) + "|")
    for t in terms:
        qs = [q for q in pairs if table[(q, "neutral")]["term"] == t]
        dist = {}
        for p in personas:
            words = [m.group(1).lower() for m in (CRITERION.search(calls[(q, p, o)]["text"]) for q in qs for o in (0, 1)) if m]
            dist[p] = collections.Counter(words)
        jsd = [fmt(js_div(dist["neutral"], dist[p])) for p in personas if p != "neutral"]
        tops = [", ".join(f"{w} {c}" for w, c in dist[p].most_common(3)) for p in personas]
        print(f"| {t} | " + " | ".join(jsd) + " | " + " | ".join(tops) + " |")

    # --- morphology of the winners
    print("\nWinner minus loser morphology, mean over pairs the condition decides consistently [95% CI].\n")
    keys = ["voxels", "rigid", "soft", "actuator"]
    print("| Condition | n | " + " | ".join(f"Δ {k}" for k in keys) + " |")
    print("|---" * (2 + len(keys)) + "|")
    for p in personas:
        diffs = collections.defaultdict(list)
        for q in pairs:
            t = table[(q, p)]
            if t["label"] == "inc":
                continue
            ta, tb = traits(t["r0"], "A"), traits(t["r0"], "B")
            sign = 1 if t["label"] == "A" else -1
            for k in keys:
                diffs[k].append(sign * (ta[k] - tb[k]))
        cells = []
        for k in keys:
            lo, hi = boot_ci(diffs[k])
            cells.append(f"{fmt(np.mean(diffs[k]) if diffs[k] else np.nan)} [{fmt(lo)}, {fmt(hi)}]")
        print(f"| {p} | {len(diffs['voxels'])} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
