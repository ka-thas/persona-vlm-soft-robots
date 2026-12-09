"""Compare archive replays across models: one row per model in out/replay/<model>/<name>/calls.jsonl.

    mise exec -- uv run python scripts/compare_replays.py            # name n4_s0
    mise exec -- uv run python scripts/compare_replays.py --name n4_s0
"""
import argparse
import json
import statistics
from pathlib import Path

REPLAY = Path(__file__).resolve().parents[1] / "out" / "replay"


def row(log):
    calls = {(r["pair"], r["order"]): r for r in map(json.loads, open(log)) if "error" not in r}
    sel = {k: (r["selection"] or "").strip().lower() for k, r in calls.items()}
    pairs = [p for p, o in calls if o == 0 and (p, 1) in calls]
    consistent = [p for p in pairs if {sel[(p, 0)], sel[(p, 1)]} == {"top", "bottom"}]
    # p(top) normalised over the two answers; "decisive" = the model puts at least 95% on one answer
    p = [r["p_top"] / (r["p_top"] + r["p_bottom"]) for r in calls.values() if r["p_top"] is not None and r["p_top"] + r["p_bottom"] > 0]
    return {
        "calls": len(calls),
        "parsed": sum(s in ("top", "bottom") for s in sel.values()),
        "top share": sum(s == "top" for s in sel.values()) / len(calls),
        "consistent": f"{len(consistent)}/{len(pairs)}",
        "agree archive": sum(sel[k] == calls[k]["archived"] for k in calls),
        "same winner": sum(sel[(p, 0)] == calls[(p, 0)]["archived"] for p in consistent),
        "decisive": sum(x < 0.05 or x > 0.95 for x in p) / len(p) if p else None,
        "median |p-0.5|": statistics.median(abs(x - 0.5) for x in p) if p else None,
        "s/call": statistics.mean(r["seconds"] for r in calls.values()),
        "out tokens": statistics.median(r["usage"]["completion_tokens"] for r in calls.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="n4_s0")
    args = ap.parse_args()
    rows = {log.parent.parent.name: row(log) for log in sorted(REPLAY.glob(f"*/{args.name}/calls.jsonl"))}
    cols = list(next(iter(rows.values())))
    print(f"{'model':38s}" + "".join(f"{c:>15s}" for c in cols))
    for model, r in rows.items():
        cells = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values()]
        print(f"{model:38s}" + "".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    main()
