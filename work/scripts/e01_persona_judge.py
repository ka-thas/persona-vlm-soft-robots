"""E01: persona-conditioned judging of archived tournament pairs (thesis-notes/agent/E01 Persona judge study.md).

Every pair is judged in every persona condition and both screen orders, with the archived images and Miyazaki's
prompt for the pair's term (role lines replaced per persona, see thesis/personas.py). Calls are appended to
out/E01/<model>/<run>/calls.jsonl. Re-running resumes, and the pair sample is prefix-stable: a larger --per-term
keeps the earlier pairs and adds new ones. Needs `scripts/serve_vlm.sh` running.

    mise exec -- uv run python scripts/e01_persona_judge.py --run E01.1 --terms adorably --per-term 20
    mise exec -- uv run python scripts/e01_persona_judge.py --run E01.2 --per-term 40
"""
import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "miyazaki"
OUT = REPO / "work" / "out" / "E01"
sys.path.insert(0, str(REPO / "work"))
from thesis import personas, vlm  # noqa: E402

TERMS = ["adorably", "weirdly", "solemnly", "dynamically", "motionlessly"]
NAME = re.compile(r"ADVERB_(\w+?)_SEED_(\d+)_results/.*generation(\d+)/.*_llm_output_(\d+)_0\.json")


def sample_pairs(term, n, seed):
    """First `n` of a fixed shuffle of the term's archived order-0 outputs, as paths relative to miyazaki/."""
    files = sorted(glob.glob(f"ADVERB_{term}_SEED_*_results/*_llmOutputs/*/*_llm_output_*_0.json", root_dir=ARCHIVE))
    random.Random(f"{seed}:{term}").shuffle(files)
    return files[:n]


def pair_info(rel0):
    """Run seed, generation, tournament and the two robot ids (top, bottom of the order-0 image) of an archived pair."""
    term, run_seed, gen, k = NAME.search(rel0).groups()
    exp = f"ADVERB_{term}_SEED_{run_seed}"
    hist = json.load(open(ARCHIVE / f"{exp}_results/{exp}_tournamentHistories/{exp}_generation{gen}/{exp}_tournament_history.json"))
    top, bottom = hist[int(k)]
    return {"run_seed": int(run_seed), "generation": int(gen), "tournament": int(k), "id_top0": top, "id_bottom0": bottom}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name, e.g. E01.1")
    ap.add_argument("--per-term", type=int, required=True)
    ap.add_argument("--terms", nargs="+", default=TERMS)
    ap.add_argument("--personas", nargs="+", default=list(personas.PERSONAS))
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--url", default=vlm.DEFAULT_URL)
    args = ap.parse_args()

    model = Path(vlm.server_info(args.url)["model_path"]).stem
    log = OUT / model / args.run / "calls.jsonl"
    done = set()
    if log.exists():
        done = {(r["pair"], r["persona"], r["order"]) for r in map(json.loads, open(log)) if "error" not in r}

    # interleave terms so a stopped run is balanced across them
    samples = {t: sample_pairs(t, args.per_term, args.sample_seed) for t in args.terms}
    pairs = [(t, samples[t][i]) for i in range(args.per_term) for t in args.terms]
    for k, (term, rel0) in enumerate(pairs):
        info = pair_info(rel0)
        for persona in args.personas:
            for order in (0, 1):
                if (rel0, persona, order) in done:
                    continue
                arch = json.load(open(ARCHIVE / rel0.replace("_0.json", f"_{order}.json")))
                image = ARCHIVE / arch["input_filepath"].split("results/", 1)[1]
                r = vlm.judge(image, personas.apply(arch["prompt"], persona), log, url=args.url, seed=arch["seed"],
                              meta={"experiment": args.run, "term": term, "pair": rel0, "order": order,
                                    "persona": persona, "archived": arch["selection"], **info})
                print(f"[{k + 1}/{len(pairs)}] {term:12s} {persona:8s} order {order}  ours {r['selection']!s:7s} "
                      f"p_top {r['p_top'] if r['p_top'] is None else round(r['p_top'], 3)}  {r['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
