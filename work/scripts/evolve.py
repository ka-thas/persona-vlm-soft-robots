"""Evolve robots with a VLM or random judge.

    uv run python scripts/evolve.py --prompt v1 --term adorably --persona child-3 --seed 100 --generations 20
    uv run python scripts/evolve.py --judge random --seed 100 --generations 20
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
