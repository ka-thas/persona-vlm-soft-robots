"""Make a finished GA run resumable with more generations, then rerun evolve.py with --generations N.

    uv run python scripts/extend_run.py out/evolve/<run> --generations 20
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from lineage import replay  # noqa: E402


def extend(path, generations):
    state = json.loads((path / "state.json").read_text())
    if not state.get("finished"):
        raise ValueError(f"{path} is not finished; resume it with evolve.py instead")
    saved = json.loads((path / "settings.json").read_text())
    old = saved["settings"]["generations"]
    last = len(list(path.glob("generations/gen_*.json"))) - 1
    if last != old - 1 or generations <= old:
        raise ValueError(f"{path}: {last + 1} saved generations, settings say {old}, asked for {generations}")
    _, _, _, population, rng = replay(path)
    (path / "state.json").write_text(json.dumps({"next_generation": last, "genotypes": [g.genes for g in population],
                                                 "rng": rng.getstate(), "session": state["session"]}))
    saved["settings"]["generations"] = generations
    saved.setdefault("extensions", []).append({"from": old, "to": generations, "resume_at": last,
                                               "date": datetime.date.today().isoformat()})
    (path / "settings.json").write_text(json.dumps(saved, indent=2))
    print(f"{path.name}: {old} -> {generations} generations, resumes at generation {last} "
          f"(session {state['session'] + 1})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="finished run directories")
    ap.add_argument("--generations", type=int, required=True, help="new total number of generations")
    args = ap.parse_args()
    for path in args.runs:
        extend(path, args.generations)


if __name__ == "__main__":
    main()
