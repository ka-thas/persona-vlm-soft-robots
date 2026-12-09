"""Exact lineage of every robot in GA runs (out/evolve/<run>/), reconstructed by replaying the run's random numbers.

thesis/ga.py breeds child k of a generation from the winner of tournament k: a copy, crossed over with the winner of
the paired tournament (k xor 1) with probability crossover_rate, then mutated. The VLM judge draws no random numbers,
so replaying random.Random(seed) (and the ga_seed stream after generation 0, if the run has one) through the same operators (thesis/genome.py), with the pairs and winners from
tournaments.jsonl, reproduces every generation. Each replayed generation is checked against the saved genotypes, and
the replay stops with an error at the first difference.

Every gene is labelled with the generation-0 robot it was inherited from, or as new if a mutation or repair changed it
since. A robot's ancestry is then the share of its 49 voxel-type genes from each generation-0 robot, so a crossover
hybrid shows as two founders, where e02_analyze.py's nearest-founder rule picks one.

    mise exec -- uv run python scripts/lineage.py --prefix E02.1              # every out/evolve/E02.1_*
    mise exec -- uv run python scripts/lineage.py out/evolve/E02.1_beautifully_neutral_s200

Prints a markdown summary per run. Writes out/analysis/lineage/<run>.csv, one row per robot and generation: parent
(winner of tournament k), co_parent and cut (crossovers only), mutated voxel-type and phase genes, and ancestry
("id:count" of the voxel-type genes, "new" for mutated ones).
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "scripts"))
from e02_analyze import EVOLVE, jsonl, last_session  # noqa: E402
from thesis import genome  # noqa: E402

NEW = -1  # origin label of a gene changed by mutation or repair


def load(path):
    settings = json.loads((path / "settings.json").read_text())["settings"]
    gens = [json.loads(p.read_text()) for p in sorted(path.glob("generations/gen_*.json"))]
    attempts = collections.defaultdict(list)
    for r in last_session(jsonl(path / "tournaments.jsonl")):
        attempts[(r["generation"], r["tournament"])].append(r)
    return settings, [[row["genotype"] for row in g] for g in gens], attempts


def check(generation, replayed, saved):
    if [g.genes for g in replayed] != saved:
        bad = next(i for i, (a, b) in enumerate(zip(replayed, saved)) if a.genes != b)
        raise ValueError(f"replay differs from the saved generation {generation} at robot {bad}")


def select(population, records, rng, settings, generation, tournament):
    """Replay one tournament (thesis/ga.py select_parent) and return the winner's index."""
    for r in sorted(records, key=lambda r: r["attempt"]):
        if r["gave_up"]:
            return (r["a"], r["b"])[rng.randint(0, 1)]
        pair = tuple(rng.sample(range(len(population)), 2))
        if pair != (r["a"], r["b"]):
            raise ValueError(f"generation {generation} tournament {tournament} attempt {r['attempt']}: "
                             f"replay draws {pair}, log has {(r['a'], r['b'])}")
        if settings["judge"] == "random":
            winner = (r["a"], r["b"])[rng.randint(0, 1)]
            if winner != r["winner"]:
                raise ValueError(f"generation {generation} tournament {tournament}: random judge diverged")
        if r["winner"] is not None:
            return r["winner"]
    raise ValueError(f"generation {generation} tournament {tournament}: log ends without a winner")


def breed(population, origins, attempts, rng, settings, generation):
    """Replay thesis/ga.py breed. Returns children, their gene origins and one record per child."""
    children, child_origins, records = [], [], []
    rate = settings["mutation_rate"]
    for t in range(0, len(population), 2):
        p = [select(population, attempts[(generation, t + i)], rng, settings, generation, t + i) for i in (0, 1)]
        genes = [list(population[p[0]].genes), list(population[p[1]].genes)]
        orig = [list(origins[p[0]]), list(origins[p[1]])]
        cut = None
        if rng.random() < settings["crossover_rate"]:
            state = rng.getstate()
            cut = rng.randint(1, genome.N_GENES - 1)  # the draw genome.crossover makes first
            rng.setstate(state)
            genes[0][cut:], genes[1][cut:] = genes[1][cut:], genes[0][cut:]
            orig[0][cut:], orig[1][cut:] = orig[1][cut:], orig[0][cut:]
            pair = genome.crossover(population[p[0]].copy(), population[p[1]].copy(), rng, rate)
        else:
            pair = population[p[0]].copy(), population[p[1]].copy()
        for i in (0, 1):
            child = genome.mutate(pair[i], rng, rate)
            changed = [j for j in range(genome.N_GENES) if child.genes[j] != genes[i][j]]
            for j in changed:
                orig[i][j] = NEW
            children.append(child)
            child_origins.append(orig[i])
            records.append({"parent": p[i], "co_parent": p[1 - i] if cut is not None else "", "cut": cut or "",
                            "type_mutations": sum(j % 2 == 0 for j in changed),
                            "phase_mutations": sum(j % 2 == 1 for j in changed)})
    return children, child_origins, records


def ancestry(origin):
    """Counts of the voxel-type genes by generation-0 robot (NEW for mutated), most common first."""
    return collections.Counter(origin[0::2]).most_common()


def fmt_ancestry(counts):
    return " ".join(f"{'new' if k == NEW else k}:{n}" for k, n in counts)


def replay(path):
    settings, saved, attempts = load(path)
    rng = random.Random(settings["seed"])
    population = genome.random_population(settings["population"], rng, settings["mutation_rate"])
    check(0, population, saved[0])
    rng = genome.breeding_rng(rng, settings.get("ga_seed"))
    origins = [[i] * genome.N_GENES for i in range(len(population))]
    rows = [{"generation": 0, "id": i, "parent": "", "co_parent": "", "cut": "", "type_mutations": "",
             "phase_mutations": "", "ancestry": fmt_ancestry(ancestry(o))} for i, o in enumerate(origins)]
    shares = [population_shares(origins)]
    for generation in range(len(saved) - 1):
        population, origins, records = breed(population, origins, attempts, rng, settings, generation)
        check(generation + 1, population, saved[generation + 1])
        rows += [{"generation": generation + 1, "id": i, **r, "ancestry": fmt_ancestry(ancestry(o))}
                 for i, (r, o) in enumerate(zip(records, origins))]
        shares.append(population_shares(origins))
    return settings, rows, shares, population, rng


def population_shares(origins):
    """Share of the population's voxel-type genes from each generation-0 robot (NEW for mutated)."""
    counts = collections.Counter(k for o in origins for k in o[0::2])
    total = sum(counts.values())
    return {k: n / total for k, n in counts.items()}


def fmt_shares(shares, n=3):
    top = sorted(((k, s) for k, s in shares.items() if k != NEW), key=lambda x: -x[1])[:n]
    return ", ".join(f"{k} {s:.2f}" for k, s in top) + f", new {shares.get(NEW, 0):.2f}"


def summary(name, settings, rows, shares):
    gens = len(shares)
    children = [r for r in rows if r["generation"] > 0]
    crossovers = sum(r["cut"] != "" for r in children) // 2
    parents = [len({r["parent"] for r in children if r["generation"] == g}) for g in range(1, gens)]
    leader = [max(((k, s) for k, s in sh.items() if k != NEW), key=lambda x: x[1]) for sh in shares]
    takeover = next((g for g, (_, s) in enumerate(leader) if s >= 0.5), None)
    print(f"**{name}** ({settings['judge']}, {settings['persona']}, seed {settings['seed']}): replay matches all "
          f"{gens} generations. {crossovers} crossovers; distinct parents per generation {min(parents)}–"
          f"{max(parents)} of {settings['population']}. Leading founder holds half the voxel genes from generation "
          f"{takeover if takeover is not None else '–'}.\n")
    print("| Generation | Voxel genes by generation-0 robot (top 3) |\n|---|---|")
    for g in sorted({0, 2, 4, 6, 8, 10, gens - 1}):
        if g < gens:
            print(f"| {g} | {fmt_shares(shares[g])} |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories")
    ap.add_argument("--prefix", help="every out/evolve/<prefix>_*")
    ap.add_argument("--out", type=Path, default=WORK / "out" / "analysis" / "lineage")
    args = ap.parse_args()
    paths = list(args.runs) + (sorted(EVOLVE.glob(f"{args.prefix}_*")) if args.prefix else [])
    if not paths:
        ap.error("no runs given")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        settings, rows, shares, _, _ = replay(path)
        with open(args.out / f"{path.name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary(path.name, settings, rows, shares)
    print(f"per-robot tables: {args.out}/<run>.csv")


if __name__ == "__main__":
    main()
