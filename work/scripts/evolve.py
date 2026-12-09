"""Evolve robots with a VLM (or random) judge as the selection operator. See thesis/ga.py for the algorithm.

    uv run python scripts/evolve.py --term dynamically --persona child --seed 100 --generations 15
    uv run python scripts/evolve.py --prompt v1 --persona child ...   # template work/prompts/v1.md
    uv run python scripts/evolve.py --judge random --generations 2          # no VLM server needed
    uv run python scripts/evolve.py --seed 100 --ga-seed 1 ...              # generation 0 of seed 100, other GA draws

Output goes to out/evolve/<name>/ (default name: <term>_<persona>_<judge>_s<seed>, with _<prompt> added for templates). Running the same command
again resumes an interrupted run from its last finished generation.
"""
import argparse
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from thesis import ga, prompt  # noqa: E402

defaults = ga.Settings()
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--term", default=defaults.term)
ap.add_argument("--prompt", default=defaults.prompt_version, choices=prompt.versions())
ap.add_argument("--persona", default=defaults.persona)
ap.add_argument("--judge", default=defaults.judge, choices=["vlm", "random"])
ap.add_argument("--seed", type=int, default=defaults.seed, help="generation 0, and the GA's draws unless --ga-seed")
ap.add_argument("--ga-seed", type=int, help="separate random stream for the draws after generation 0 (tournament "
                "pairs, crossover, mutation): the same --seed with different --ga-seed gives runs that share "
                "generation 0 and differ only by chance")
ap.add_argument("--generations", type=int, default=defaults.generations)
ap.add_argument("--population", type=int, default=defaults.population)
ap.add_argument("--focus", default=defaults.focus, choices=["shape", "move"])
ap.add_argument("--url", default=defaults.vlm_url, help="llama.cpp server")
ap.add_argument("--name", help="run directory under out/evolve/")
args = ap.parse_args()

settings = ga.Settings(term=args.term, prompt_version=args.prompt, persona=args.persona, judge=args.judge,
                       seed=args.seed, ga_seed=args.ga_seed, generations=args.generations, population=args.population, focus=args.focus,
                       vlm_url=args.url)
suffix = "" if args.prompt == "miyazaki" else f"_{args.prompt}"
if args.ga_seed is not None:
    suffix += f"_ga{args.ga_seed}"
name = args.name or f"{args.term}_{args.persona}_{args.judge}_s{args.seed}{suffix}"
ga.run(settings, WORK / "out" / "evolve" / name)
