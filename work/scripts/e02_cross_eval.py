"""E02.3: cross-evaluation of evolved populations. Each persona judges every persona's final robots.

thesis-notes/agent/E02.3 design.md. Fixed pairs, no evolution: the final generation of each run in --runs is judged
by every persona in --judges with the run's own prompt template and term, so a judge sees exactly what the GA showed.

Stages:
  gen0  robot i of a final population meets generation-0 robot opp(i) of the same seed (the same opponent for every
        population of that seed), as in Miyazaki's Fig. 4. Judged by every judge.
  h2h   robot i of population P meets robot i of population Q (same seed). Judged by the two owners and, for pairs of
        story personas, neutral. Population pairs in H2H below.

Every pair is judged in both screen orders (order 0: the evolved robot, or P's robot, on top). Robots per population:
the first --per-pop of a fixed shuffle (--sample-seed) that prefers distinct genotypes, since final populations are
converged. The pairs are identical for every judge. Each robot is re-simulated from its saved genotype and checked
against its saved displacement, so run this on the host type that ran the GA (blitzen/donner; kodama differs by ~3e-6).

Calls go to out/E02.3/<model>/<run>/calls[.part<k>of<n>].jsonl, pair images to .../images/. Re-running resumes,
reading every calls*.jsonl of the run. --part k/n takes every n-th robot pair (all judges and both orders of it), so
two hosts can share one run on the NFS home; to finish on one host, rerun with --part 0/1.
Needs `scripts/serve_vlm.sh` running (not for --dry-run).

    mise exec -- uv run python scripts/e02_cross_eval.py --stage gen0 --run E02.3 --part 0/2
    mise exec -- uv run python scripts/e02_cross_eval.py --stage h2h --run E02.3_h2h --per-pop 10
    mise exec -- uv run python scripts/e02_cross_eval.py --stage gen0 --run E02.3_test --judges neutral --seeds 100 --per-pop 2
"""
import argparse
import json
import random
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
EVOLVE = WORK / "out" / "evolve"
OUT = WORK / "out" / "E02.3"
sys.path.insert(0, str(WORK))
from thesis import ga, genome, prompt, render, sim, vlm  # noqa: E402

STORIES = ["child-3", "child-4", "adult-1", "adult-2", "artist-1", "artist-2", "engineer-3", "engineer-4"]
JUDGES = STORIES + ["neutral"]
SEEDS = [100, 200, 300, 400, 500]
DEFAULT_RUNS = ["E02.2_adorably_{p}_s{s}".format(p=p, s="{s}") for p in JUDGES] + \
    ["E02.2_adorably_neutral_s{s}_ga1", "E02.2_adorably_neutral_s{s}_ga2", "E02.1_beautifully_random_s{s}"]

# h2h population pairs (P, Q): story vs neutral, within type, across stories; neutral vs its noise references (null)
H2H = ([(p, "neutral") for p in STORIES]
       + [("child-3", "child-4"), ("adult-1", "adult-2"), ("artist-1", "artist-2"), ("engineer-3", "engineer-4")]
       + [(c, a) for c in ("child-3", "child-4") for a in ("adult-1", "adult-2")]
       + [(e, a) for e in ("engineer-3", "engineer-4") for a in ("artist-1", "artist-2")]
       + [("neutral", "neutral_ga1"), ("neutral", "neutral_ga2")])


def h2h_judges(p, q, judges):
    """The two owners of a population pair, plus neutral when both are story personas."""
    owners = [x for x in dict.fromkeys([p.split("_ga")[0], q.split("_ga")[0]])]
    if "neutral" not in owners:
        owners.append("neutral")
    return [j for j in owners if j in judges]


# ── Runs and robots ─────────────────────────────────────────────────────────

def load_run(path):
    """Settings, population label and the last saved generation of one GA run."""
    saved = json.loads((path / "settings.json").read_text())
    s = saved["settings"]
    if s["judge"] == "random":
        label = "random"
    else:
        label = s["persona"] + (f"_ga{s['ga_seed']}" if s.get("ga_seed") is not None else "")
    gens = sorted(int(p.stem.split("_")[1]) for p in (path / "generations").glob("gen_*.json"))
    if not json.loads((path / "state.json").read_text()).get("finished"):
        raise ValueError(f"{path.name} is not finished")
    return {"name": path.name, "label": label, "seed": s["seed"], "settings": s, "prompt": saved["prompt"],
            "camera": render.Camera(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["camera"].items()}),
            "generation": gens[-1], "rows": json.loads((path / "generations" / f"gen_{gens[-1]:03d}.json").read_text()),
            "gen0": json.loads((path / "generations" / "gen_000.json").read_text())}


def pick(rows, n, rng):
    """`n` robot ids: a shuffle of the population, distinct genotypes first, then repeats in the same shuffle."""
    ids = [r["id"] for r in rows]
    rng.shuffle(ids)
    genes = {r["id"]: tuple(r["genotype"]) for r in rows}
    seen, first, rest = set(), [], []
    for i in ids:
        (rest if genes[i] in seen else first).append(i)
        seen.add(genes[i])
    return (first + rest)[:n], len(first)


def traits(row):
    v = row["voxels"]
    n = sum(v.values())
    return {"voxels": n, "rigid": v["rigid"] / n, "soft": v["soft"] / n,
            "actuator": (v["h_actuator"] + v["v_actuator"]) / n, "displacement_x": row["displacement_x"]}


class Robots:
    """Re-simulates robots on first use and checks them against the run's saved displacement."""

    def __init__(self, check=True):
        self.runs, self.check = {}, check

    def get(self, key, row):
        if key not in self.runs:
            g = genome.Genome(row["genotype"])
            run = sim.simulate(g.body, g.actuator_phases)
            moved = float(run.x[-1] - run.x0)
            if self.check and abs(moved - row["displacement_x"]) > 1e-6:
                raise RuntimeError(f"{key}: displacement {moved} != saved {row['displacement_x']}; "
                                   "re-simulation differs on this host (run on blitzen/donner, or --no-check to look)")
            self.runs[key] = run
        return self.runs[key]


# ── Pairs ───────────────────────────────────────────────────────────────────

def build_pairs(stage, runs, judges, per_pop, sample_seed):
    """Work units: one robot pair with the judges that see it. Seed by seed, then robot index, so a partial run
    is balanced across populations and judges."""
    by_seed = {}
    for r in runs:
        by_seed.setdefault(r["seed"], {})[r["label"]] = r
    units, picks = [], {}
    for seed in sorted(by_seed):
        pops = by_seed[seed]
        for label, r in pops.items():
            picks[seed, label] = pick(r["rows"], per_pop, random.Random(f"{sample_seed}:{seed}:{label}"))
        if stage == "gen0":
            gen0 = next(iter(pops.values()))["gen0"]
            for r in pops.values():  # every run of a seed starts from the same generation 0
                if [x["genotype"] for x in r["gen0"]] != [x["genotype"] for x in gen0]:
                    raise ValueError(f"{r['name']}: generation 0 differs from the other runs of seed {seed}")
            opp = list(range(len(gen0)))
            random.Random(f"{sample_seed}:{seed}:gen0").shuffle(opp)
            for i in range(per_pop):
                for label in sorted(pops):
                    a = picks[seed, label][0][i]
                    units.append({"seed": seed, "index": i, "pop_a": label, "run_a": pops[label]["name"], "id_a": a,
                                  "pop_b": "gen0", "run_b": pops[label]["name"], "id_b": opp[i], "judges": judges})
        else:
            for i in range(per_pop):
                for p, q in H2H:
                    if p not in pops or q not in pops:
                        continue
                    js = h2h_judges(p, q, judges)
                    if js:
                        units.append({"seed": seed, "index": i, "pop_a": p, "run_a": pops[p]["name"],
                                      "id_a": picks[seed, p][0][i], "pop_b": q, "run_b": pops[q]["name"],
                                      "id_b": picks[seed, q][0][i], "judges": js})
    return units, picks


def row_of(runs_by_name, run, pop, rid):
    r = runs_by_name[run]
    rows = r["gen0"] if pop == "gen0" else r["rows"]
    row = rows[rid]
    assert row["id"] == rid
    return row


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["gen0", "h2h"])
    ap.add_argument("--run", required=True, help="name under out/E02.3/<model>/, e.g. E02.3 or E02.3_h2h")
    ap.add_argument("--runs", nargs="+", help="GA run names or dirs; default: the E02.2 adorably populations, "
                    "neutral ga1/ga2 and E02.1 beautifully random, for --seeds")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--judges", nargs="+", default=JUDGES)
    ap.add_argument("--term", help="default: the term of the runs (the random runs' term is ignored)")
    ap.add_argument("--per-pop", type=int, default=20, help="robots per population (h2h: use 10)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="k/n: this host takes every n-th robot pair, starting at k")
    ap.add_argument("--dry-run", action="store_true", help="simulate and draw the pair images, no VLM calls")
    ap.add_argument("--no-check", action="store_true", help="skip the displacement check (look only, not for runs)")
    ap.add_argument("--url", default=vlm.DEFAULT_URL)
    args = ap.parse_args()
    k, n = map(int, args.part.split("/"))

    names = args.runs or [r.format(s=s) for s in args.seeds for r in DEFAULT_RUNS]
    runs = [load_run(Path(x) if "/" in x else EVOLVE / x) for x in names]
    runs = [r for r in runs if r["seed"] in args.seeds]
    runs_by_name = {r["name"]: r for r in runs}

    # one prompt template, camera and focus across the runs, and a term from the VLM runs
    vlm_runs = [r for r in runs if r["label"] != "random"]
    for key, group in (("prompt_version", vlm_runs), ("focus", vlm_runs), ("camera", runs)):
        values = {json.dumps(r["settings"][key]) for r in group}
        if len(values) != 1:
            raise ValueError(f"the runs differ in {key}: {values}")
    terms = {r["settings"]["term"] for r in vlm_runs}
    term = args.term or (terms.pop() if len(terms) == 1 else None)
    if term is None:
        raise ValueError(f"the VLM runs have several terms {terms}; pass --term")
    version, focus, camera = vlm_runs[0]["settings"]["prompt_version"], vlm_runs[0]["settings"]["focus"], runs[0]["camera"]
    prompts = {j: prompt.build(term, j, camera, focus, version=version) for j in args.judges}
    for r in vlm_runs:  # each judge's prompt is the one that selected its own population
        p = r["settings"]["persona"]
        if p in prompts and r["settings"]["term"] == term and prompts[p] != r["prompt"]:
            raise ValueError(f"{r['name']}: its prompt differs from the one built now; was a persona file edited?")
    vlm_seed, temperature = ga.Settings().vlm_seed, ga.Settings().temperature

    units, picks = build_pairs(args.stage, runs, args.judges, args.per_pop, args.sample_seed)
    distinct = {f"s{s} {lab}": d for (s, lab), (_, d) in picks.items() if d < args.per_pop}
    mine = units[k::n]
    calls = sum(2 * len(u["judges"]) for u in mine)
    print(f"{args.stage}: {len(runs)} populations, term {term}, prompt {version}, judges {args.judges}")
    print(f"{len(units)} robot pairs, part {k}/{n}: {len(mine)} pairs, {calls} calls")
    if distinct:
        print(f"populations with fewer than {args.per_pop} distinct genotypes (repeats fill up): {distinct}")

    model = "dry-run" if args.dry_run else Path(vlm.server_info(args.url)["model_path"]).stem
    run_dir = OUT / model / args.run
    image_dir = run_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / ("calls.jsonl" if n == 1 else f"calls.part{k}of{n}.jsonl")
    done = set()
    for f in run_dir.glob("calls*.jsonl"):
        done |= {(r["unit"], r["judge"], r["order"]) for r in map(json.loads, open(f)) if "error" not in r}
    (run_dir / "pairs.json").write_text(json.dumps({"stage": args.stage, "term": term, "prompt_version": version,
                                                    "sample_seed": args.sample_seed, "per_pop": args.per_pop,
                                                    "units": units}, indent=1))

    robots = Robots(check=not args.no_check)
    for m, u in enumerate(mine):
        unit = f"s{u['seed']}/{u['pop_a']}_{u['id_a']:02d}_vs_{u['pop_b']}_{u['id_b']:02d}"
        row_a = row_of(runs_by_name, u["run_a"], u["pop_a"], u["id_a"])
        row_b = row_of(runs_by_name, u["run_b"], u["pop_b"], u["id_b"])
        images = []
        for order in (0, 1):
            image = image_dir / f"{unit.replace('/', '_')}_order{order}.png"
            if not image.exists():
                key = lambda run, pop, rid: (u["seed"], "gen0", rid) if pop == "gen0" else (run, rid)  # gen0 is shared
                a = robots.get(key(u["run_a"], u["pop_a"], u["id_a"]), row_a)
                b = robots.get(key(u["run_b"], u["pop_b"], u["id_b"]), row_b)
                top, bottom = (a, b) if order == 0 else (b, a)
                tmp = image.with_suffix(".tmp.png")
                render.pair(top, bottom, camera).save(tmp)
                tmp.replace(image)
            images.append(image)
        if args.dry_run:
            print(f"[{m + 1}/{len(mine)}] {unit}", flush=True)
            continue
        info = {"experiment": args.run, "stage": args.stage, "unit": unit, "seed": u["seed"], "index": u["index"],
                "pop_a": u["pop_a"], "run_a": u["run_a"], "id_a": u["id_a"],
                "pop_b": u["pop_b"], "run_b": u["run_b"], "id_b": u["id_b"],
                "traits_a": traits(row_a), "traits_b": traits(row_b),
                "term": term, "prompt_version": version, "part": args.part}
        for judge in u["judges"]:
            for order in (0, 1):
                if (unit, judge, order) in done:
                    continue
                r = vlm.judge(images[order], prompts[judge], log, url=args.url, temperature=temperature,
                              seed=vlm_seed, meta={**info, "judge": judge, "order": order,
                                                   "top": "a" if order == 0 else "b"})
                p = r["p_top"]
                print(f"[{m + 1}/{len(mine)}] {unit:44s} {judge:10s} order {order}  {r['selection']!s:7s} "
                      f"p_top {p if p is None else round(p, 3)}  {r['seconds']:.1f}s", flush=True)
    print(f"done: part {k}/{n} of {run_dir}")


if __name__ == "__main__":
    main()
