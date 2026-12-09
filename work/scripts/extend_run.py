"""Make a finished GA run (out/evolve/<run>/) resumable with more generations.

A finished run's state.json keeps only {"finished": true}, so evolve.py can't continue it. Its last generation was
saved but never bred, and nothing drew random numbers after the last breeding. So the state a longer run would carry
into that generation is the saved last population plus the random state after replaying the run (lineage.py, which
checks every generation against the saved genotypes). This script writes that state.json and raises `generations` in
settings.json (recording the change under "extensions"). Then

    mise exec -- uv run python scripts/evolve.py <the run's own arguments> --generations 20

resumes at the old last generation as a new session, and the run continues exactly as if it had been started with
20 generations: the VLM judge draws no random numbers, and the random judge draws from the restored generator.

    .venv/bin/python scripts/extend_run.py out/evolve/E02.1_beautifully_* --generations 20

The replay is plain Python, so it can run on a copy of the run (e.g. on the Mac) and the two files can be copied back.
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
