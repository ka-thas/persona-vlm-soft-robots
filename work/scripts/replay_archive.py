"""Replay archived tournament pairs from Miyazaki's runs through the local VLM server and compare with the archived choices.

Samples `--per-term` accepted pairs per term (both screen orders) and appends every call to
out/replay/<model>/<name>/calls.jsonl, where <model> is the weights file the server reports.
Re-running with the same arguments resumes: calls already in the log are skipped. Needs `scripts/serve_vlm.sh` running.

    mise exec -- uv run python scripts/replay_archive.py --per-term 4 --sample-seed 0
    mise exec -- uv run python scripts/replay_archive.py --per-term 4 --sample-seed 0 --summary-only --model gemma-3-12b-it-Q4_K_M
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "miyazaki"
sys.path.insert(0, str(REPO / "work"))
from thesis import vlm  # noqa: E402

TERMS = ["adorably", "weirdly", "solemnly", "dynamically", "motionlessly"]


def sample_pairs(per_term, seed):
    """Archived output JSONs of screen order 0, `per_term` per term, as paths relative to miyazaki/."""
    rng = random.Random(seed)
    pairs = []
    for term in TERMS:
        files = sorted(glob.glob(f"ADVERB_{term}_SEED_*_results/*_llmOutputs/*/*_llm_output_*_0.json", root_dir=ARCHIVE))
        pairs += [(term, f) for f in rng.sample(files, per_term)]
    return pairs


def archived_image(arch):
    # input_filepath is relative to miyazaki/code at run time; the archive keeps results/ contents directly under miyazaki/
    return ARCHIVE / arch["input_filepath"].split("results/", 1)[1]


def summarize(log_path):
    recs = [json.loads(line) for line in open(log_path)]
    calls = {(r["pair"], r["order"]): r for r in recs if "error" not in r}
    rows = []
    for term in TERMS:
        n = agree = pairs = consistent = same = 0
        for (pair, order), r in calls.items():
            if r["term"] != term or order != 0 or (pair, 1) not in calls:
                continue
            r1 = calls[(pair, 1)]
            sel0, sel1 = (r["selection"] or "").lower(), (r1["selection"] or "").lower()
            pairs += 1
            n += 2
            agree += (sel0 == r["archived"]) + (sel1 == r1["archived"])
            ok = {sel0, sel1} == {"top", "bottom"}
            consistent += ok
            same += ok and sel0 == r["archived"]
        rows.append((term, agree, n, consistent, same, pairs))
    print(f"{'term':13s} {'calls agree':>12s} {'consistent':>11s} {'same winner':>12s}")
    for term, agree, n, consistent, same, pairs in rows + [("TOTAL", *map(sum, list(zip(*rows))[1:]))]:
        print(f"{term:13s} {agree:>5}/{n:<6} {consistent:>5}/{pairs:<5} {same:>6}/{pairs:<5}")
    sels = [r["selection"] for r in calls.values()]
    secs = [r["seconds"] for r in calls.values()]
    print(f"selections (raw): { {s: sels.count(s) for s in sorted(set(map(str, sels)))} }")
    print(f"mean {sum(secs) / len(secs):.1f} s/call over {len(secs)} calls; errors: {len(recs) - len(calls)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-term", type=int, default=4)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--name", help="output subdirectory (default: n<per-term>_s<sample-seed>)")
    ap.add_argument("--model", help="results folder under out/replay/ (default: the server's weights file name)")
    ap.add_argument("--url", default=vlm.DEFAULT_URL)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    model = args.model or Path(vlm.server_info(args.url)["model_path"]).stem
    out = REPO / "work" / "out" / "replay" / model / (args.name or f"n{args.per_term}_s{args.sample_seed}")
    log = out / "calls.jsonl"
    if not args.summary_only:
        done = set()
        if log.exists():
            done = {(r["pair"], r["order"]) for r in map(json.loads, open(log)) if "error" not in r}
        pairs = sample_pairs(args.per_term, args.sample_seed)
        for k, (term, rel0) in enumerate(pairs):
            for order in (0, 1):
                rel = rel0[: -len("_0.json")] + f"_{order}.json"
                if (rel0, order) in done:
                    continue
                arch = json.load(open(ARCHIVE / rel))
                # the archived prompt and seed are the ones Miyazaki's run used for this call
                r = vlm.judge(archived_image(arch), arch["prompt"], log, url=args.url, seed=arch["seed"],
                              meta={"term": term, "pair": rel0, "order": order, "archived": arch["selection"]})
                print(f"[{k + 1}/{len(pairs)}] {term:12s} order {order}  archived {arch['selection']:6s} "
                      f"ours {r['selection']!s:7s} p_top {r['p_top']:.3f}  {r['seconds']:.1f}s", flush=True)
    summarize(log)


if __name__ == "__main__":
    main()
