"""E01.3: persona-conditioned judging of pairs drawn with our renderer, judged with a prompt template.

Option (a) of thesis-notes/agent/Richer persona descriptions.md: the same input as E02 (thesis/render.py images,
`--prompt v1` with persona files from prompts/personas/), so label personas, life-story personas and the
neutral/paraphrase floor are compared on exactly what the GA shows the VLM.

Robots: Miyazaki's generation 0 for each population seed (the GA's own initial population, unselected and varied).
Pairs: two robots of the same population, as in a GA tournament. The pair sample is prefix-stable (a larger
--per-term keeps the earlier pairs) and the same robot pairs are used for every term. Every pair is judged in every
persona condition and both screen orders. Calls are appended to out/E01/<model>/<run>/calls.jsonl, the pair images
go to out/E01/<model>/<run>/images/. Re-running resumes. Analyse with scripts/e01_analyze.py --run <run>.
Needs `scripts/serve_vlm.sh` running.

    mise exec -- uv run python scripts/e01_rendered_judge.py --run E01.3 --per-term 100 --terms dynamically weirdly

--grid and --view (E04) change the body grid and the camera's frame width in voxels. Only the defaults (7, 12)
give Miyazaki's generation 0.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "out" / "E01"
sys.path.insert(0, str(WORK))
from thesis import ga, genome, prompt, render, sim, vlm  # noqa: E402

PERSONAS = ["neutral", "paraphrase", "child", "child-1", "child-2", "neutral_long"]  # add engineer engineer-1 engineer-2 via --personas
POPULATION_SEEDS = [100, 200, 300, 400, 500]  # Miyazaki's seeds


def populations(seeds, size, width=genome.WIDTH):
    """{seed: genomes of generation 0}, built exactly as ga.run does, so at width 7 they equal Miyazaki's archive."""
    defaults = ga.Settings()
    return {s: genome.random_population(size, random.Random(s), defaults.mutation_rate, width) for s in seeds}


def sample_pairs(seeds, size, n, sample_seed):
    """First `n` of a fixed shuffle: (population seed, top id in order 0, bottom id in order 0), seeds interleaved."""
    per_seed = []
    for s in seeds:
        rng = random.Random(f"{sample_seed}:{s}")
        pairs = [(i, j) if rng.random() < 0.5 else (j, i) for i, j in itertools.combinations(range(size), 2)]
        rng.shuffle(pairs)
        per_seed.append([(s, a, b) for a, b in pairs])
    interleaved = [p for group in itertools.zip_longest(*per_seed) for p in group if p is not None]
    return interleaved[:n]


def traits(g):
    types = g.genes[0::2]
    n = sum(t != 0 for t in types)
    return {"voxels": n, "rigid": types.count(1) / n, "soft": types.count(2) / n,
            "actuator": (types.count(3) + types.count(4)) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name, e.g. E01.3")
    ap.add_argument("--per-term", type=int, required=True)
    ap.add_argument("--terms", nargs="+", default=["dynamically", "weirdly"])
    ap.add_argument("--personas", nargs="+", default=PERSONAS)
    ap.add_argument("--prompt", default="v1", help="prompt template in prompts/ (not 'miyazaki')")
    ap.add_argument("--population-seeds", type=int, nargs="+", default=POPULATION_SEEDS)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--url", default=vlm.DEFAULT_URL)
    ap.add_argument("--grid", type=int, default=genome.WIDTH, help="body grid width in voxels")
    ap.add_argument("--view", type=float, default=render.Camera().view, help="camera frame width in voxels")
    ap.add_argument("--images-only", action="store_true", help="render the pair images and stop (no VLM)")
    args = ap.parse_args()

    # fail before any VLM call if a persona file or the template is missing
    camera, focus = render.Camera(view=args.view), "shape"
    prompts = {(t, p): prompt.build(t, p, camera, focus, version=args.prompt) for t in args.terms for p in args.personas}

    model = "images-only" if args.images_only else Path(vlm.server_info(args.url)["model_path"]).stem
    run_dir = OUT / model / args.run
    log, image_dir = run_dir / "calls.jsonl", run_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if log.exists():
        done = {(r["pair"], r["persona"], r["order"]) for r in map(json.loads, open(log)) if "error" not in r}

    size = ga.Settings().population
    pops = populations(args.population_seeds, size, args.grid)
    pairs = sample_pairs(args.population_seeds, size, args.per_term, args.sample_seed)
    runs = {}  # (seed, id) -> sim.Run, simulated on first use

    def robot(seed, rid):
        if (seed, rid) not in runs:
            g = pops[seed][rid]
            runs[(seed, rid)] = sim.simulate(g.body, g.actuator_phases)
        return runs[(seed, rid)]

    # each robot pair is judged for every term before the next pair, so a stopped run is balanced across terms
    for k, (seed, a, b) in enumerate(pairs):
        info = {"pop_seed": seed, "id_top0": a, "id_bottom0": b, "grid": args.grid, "view": args.view,
                "traits_A": traits(pops[seed][a]), "traits_B": traits(pops[seed][b])}
        for order in (0, 1):
            image = image_dir / f"s{seed}_{a:02d}_{b:02d}_order{order}.png"
            if not image.exists():
                top, bottom = (a, b) if order == 0 else (b, a)
                render.pair(robot(seed, top), robot(seed, bottom), camera).save(image)
        if args.images_only:
            continue
        for term in args.terms:
            pair = f"{term}/s{seed}_{a:02d}_{b:02d}"
            for persona in args.personas:
                for order in (0, 1):
                    if (pair, persona, order) in done:
                        continue
                    image = image_dir / f"s{seed}_{a:02d}_{b:02d}_order{order}.png"
                    r = vlm.judge(image, prompts[(term, persona)], log, url=args.url, seed=ga.Settings().vlm_seed,
                                  meta={"experiment": args.run, "term": term, "pair": pair, "order": order,
                                        "persona": persona, "prompt_version": args.prompt, **info})
                    p = r["p_top"]
                    print(f"[{k + 1}/{len(pairs)}] {term:12s} {persona:14s} order {order}  {r['selection']!s:7s} "
                          f"p_top {p if p is None else round(p, 3)}  {r['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
