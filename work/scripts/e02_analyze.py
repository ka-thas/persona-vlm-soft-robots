"""Measures for E02 (thesis-notes/agent/E02 Persona evolution runs.md) from GA runs in out/evolve/<run>/.

    mise exec -- uv run python scripts/e02_analyze.py --prefix E02.1              # every out/evolve/E02.1_*
    mise exec -- uv run python scripts/e02_analyze.py out/evolve/E02.1_weirdly_*  # or run dirs by hand

Runs are grouped by term (from settings.json). The condition of a run is its persona, or "random" for the random
judge; random is the drift baseline every VLM run is compared with. The random judge never sees the term, so a term
without random runs of its own borrows those of another term (E02.2 adorably uses E02.1's beautifully random runs). Descriptive only: one seed per condition gives
no error bars across runs, so nothing here is a test.

Runs made with `evolve.py --ga-seed` share generation 0 with the run of the same seed but draw their own tournament
pairs and mutations. They are labelled "<condition> ga<N>" and kept apart everywhere. Where a random or neutral run
of the same seed serves as reference, the run without a ga-seed is preferred. If a term has several runs of one
condition and seed, a "Noise reference" section compares the spread between those replicates with the distance
between conditions.

A stopped run redoes its unfinished generation on resume, so its tournaments.jsonl and calls.jsonl can hold that
generation twice. Only the records of the last session that judged a generation are counted.

Prints markdown tables for the note. Writes per_generation.csv and the figures traits_<term>.png (trait
trajectories) and pca_<term>.png (population centroids in a PCA of all bodies) to out/analysis/<prefix>/.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from e01_analyze import CHILDISH, CRITERION, js_div  # noqa: E402

EVOLVE = WORK / "out" / "evolve"
ORDER = ["random", "neutral", "paraphrase", "child", "child-1", "child-2", "child-3", "child-4", "adult", "adult-1",
         "adult-2", "engineer", "engineer-1", "engineer-2", "engineer-3", "engineer-4", "artist", "artist-1",
         "artist-2", "dancer", "dancer-1", "dancer-2", "neutral_long"]
# colour follows the condition, so a condition keeps its colour in every figure and experiment
COLORS = {"neutral": "#2a78d6", "child": "#eb6834", "engineer": "#1baf7a", "child-1": "#eda100",
          "child-2": "#e87ba4", "engineer-1": "#008300", "engineer-2": "#6250d6", "paraphrase": "#e34948",
          "child-3": "#c2185b", "adult": "#7d3fc1", "adult-1": "#00a3b8",
          # E02.2: picked so all nine adorably conditions plus random differ to normal vision (OKLab dE >= 12)
          "child-4": "#cc572a", "adult-2": "#8f539d", "artist-1": "#b58bf9", "artist-2": "#6c1998",
          "engineer-3": "#7cba10", "engineer-4": "#1c5d07"}
RANDOM_COLOR, OTHER_COLOR = "#8a8985", "#52514e"
VOXEL_TYPES = ["rigid", "soft", "h_actuator", "v_actuator"]
TRAITS = ["voxels", *VOXEL_TYPES, "actuator_share", "displacement_x", "path_length_x"]


def jsonl(path):
    return [json.loads(line) for line in open(path)] if path.exists() else []


def last_session(records):
    """Keep, per generation, only the records of the last session that worked on it."""
    last = {}
    for r in records:
        last[r["generation"]] = max(last.get(r["generation"], 0), r.get("session", 0))
    return [r for r in records if r.get("session", 0) == last[r["generation"]]]


def load_run(path):
    s = json.loads((path / "settings.json").read_text())["settings"]
    gens = sorted(path.glob("generations/gen_*.json"))
    state = json.loads((path / "state.json").read_text()) if (path / "state.json").exists() else {}
    return {
        "name": path.name, "term": s["term"], "seed": s["seed"], "ga_seed": s.get("ga_seed"), "settings": s,
        "condition": "random" if s["judge"] == "random" else s["persona"],
        "finished": bool(state.get("finished")),
        "populations": [json.loads(g.read_text()) for g in gens],
        "tournaments": last_session(jsonl(path / "tournaments.jsonl")),
        "calls": last_session(jsonl(path / "calls.jsonl")),
    }


def bodies(population):
    """Voxel types (49 per robot, row-major) as an int array; the phase genes are left out because only the
    actuators use theirs."""
    return np.array([row["genotype"][0::2] for row in population])


def mean_hamming(a, b=None):
    """Mean number of differing cells, over all pairs within `a`, or over all pairs between `a` and `b`."""
    if b is None:
        d = (a[:, None, :] != a[None, :, :]).sum(-1)
        return d[np.triu_indices(len(a), 1)].mean()
    return (a[:, None, :] != b[None, :, :]).sum(-1).mean()


def founders(generation0, population):
    """Index of the nearest generation-0 robot (Hamming over voxel types) for every robot of `population`. With a
    mutation rate of 0.01 per gene, a lineage stays much closer to its generation-0 ancestor than to the others."""
    return (population[:, None, :] != generation0[None, :, :]).sum(-1).argmin(1)


def founder_takeover(run):
    """(most common founder in the last generation, its count there, mean distance to it, first generation in which
    it is the nearest founder of at least half the population)."""
    g0 = bodies(run["populations"][0])
    last = bodies(run["populations"][-1])
    near = founders(g0, last)
    f, n = collections.Counter(near.tolist()).most_common(1)[0]
    dist = (last[near == f] != g0[f]).sum(-1).mean()
    first = next((g for g, p in enumerate(run["populations"])
                  if (founders(g0, bodies(p)) == f).sum() >= len(p) / 2), None)
    return f, n, dist, first


def cell_entropy(b):
    """Mean over cells of the entropy (bits) of the voxel type across the population."""
    h = []
    for column in b.T:
        p = np.bincount(column, minlength=5) / len(column)
        p = p[p > 0]
        h.append(-(p * np.log2(p)).sum())
    return float(np.mean(h))


def kind(answers):
    """Answer pattern of one attempt: tb/bt are consistent, tt/bb position bias, "unparsed" anything else."""
    pair = tuple(str(a).strip().lower() for a in answers)
    return {("top", "bottom"): "tb", ("bottom", "top"): "bt", ("top", "top"): "tt",
            ("bottom", "bottom"): "bb"}.get(pair, "unparsed")


def per_generation(run):
    """One row of traits, diversity and selection measures per saved generation."""
    attempts = collections.defaultdict(list)
    for t in run["tournaments"]:
        attempts[t["generation"]].append(t)
    rows = []
    for g, population in enumerate(run["populations"]):
        b = bodies(population)
        values = {"voxels": [(x != 0).sum() for x in b]}
        for v in VOXEL_TYPES:
            values[v] = [row["voxels"][v] for row in population]
        values["actuator_share"] = [(r["voxels"]["h_actuator"] + r["voxels"]["v_actuator"]) / n
                                    for r, n in zip(population, values["voxels"])]
        values["displacement_x"] = [r["displacement_x"] for r in population]
        values["path_length_x"] = [r["path_length_x"] for r in population]
        row = {"run": run["name"], "term": run["term"], "condition": run["condition"], "seed": run["seed"],
               "ga_seed": "" if run["ga_seed"] is None else run["ga_seed"], "generation": g}
        for k in TRAITS:
            row[f"{k}_mean"], row[f"{k}_sd"] = float(np.mean(values[k])), float(np.std(values[k]))
        row["hamming"] = float(mean_hamming(b))
        row["distinct_bodies"] = len({tuple(x) for x in b})
        row["cell_entropy"] = cell_entropy(b)
        tried = [t for t in attempts.get(g, []) if not t["gave_up"]]
        kinds = collections.Counter(kind(t["answers"]) for t in tried if t["answers"])
        row["attempts"] = len(tried)
        row["rejected"] = sum(t["winner"] is None for t in tried)
        row["rejection_rate"] = row["rejected"] / len(tried) if tried else np.nan
        row["tt"], row["bb"], row["unparsed"] = kinds["tt"], kinds["bb"], kinds["unparsed"]
        row["gave_up"] = sum(t["gave_up"] for t in attempts.get(g, []))
        rows.append(row)
    return rows


def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def label(run, multi_seed):
    text = f"{run['condition']} s{run['seed']}" if multi_seed else run["condition"]
    return text if run["ga_seed"] is None else f"{text} ga{run['ga_seed']}"


def noise_reference(tr, stats, labels, common):
    """Replicates (same condition and seed, different ga-seed) against different conditions of the same seed."""
    groups = collections.defaultdict(list)
    for r in tr:
        groups[(r["condition"], r["seed"])].append(r)
    if not any(len(g) > 1 for g in groups.values()):
        return
    last = {r["name"]: bodies(r["populations"][common]) for r in tr}
    between = lambda a, b: float(mean_hamming(last[a["name"]], last[b["name"]]))
    span = lambda xs, d=1: "–" if not xs else f"{fmt(float(np.mean(xs)), d)} ({fmt(min(xs), d)}–{fmt(max(xs), d)})"
    print(f"### Noise reference (generation {common})\n")
    print("Runs of one condition and seed that differ only in the GA's random stream (`--ga-seed`). Distances are "
          "mean Hamming distances over the 49 voxel-type genes: mean (min–max) over pairs of runs.\n")
    rows = []
    for (cond, seed), g in groups.items():
        if len(g) < 2:
            continue
        voxels = [stats[r["name"]][common]["voxels_mean"] for r in g]
        pairs = [between(a, b) for i, a in enumerate(g) for b in g[i + 1:]]
        rows.append([f"{cond} s{seed}", len(g), ", ".join(str(founder_takeover(r)[0]) for r in g),
                     f"{fmt(min(voxels))}–{fmt(max(voxels))} (sd {fmt(float(np.std(voxels)))})",
                     span([float(mean_hamming(last[r['name']])) for r in g]), span(pairs)])
    table(["Condition", "Runs", "Founders", "Mean voxels, range over runs", "Within a run", "Between replicates"], rows)

    print("The same distance between runs of different VLM conditions with the same seed, for comparison. A persona "
          "difference counts only if it is clearly larger than the distance between replicates.\n")
    rows = []
    vlm = sorted({r["condition"] for r in tr if r["condition"] != "random"})
    for i, a in enumerate(vlm):
        for b in vlm[i + 1:]:
            d = [between(x, y) for x in tr for y in tr
                 if x["condition"] == a and y["condition"] == b and x["seed"] == y["seed"]]
            dv = [abs(stats[x["name"]][common]["voxels_mean"] - stats[y["name"]][common]["voxels_mean"])
                  for x in tr for y in tr if x["condition"] == a and y["condition"] == b and x["seed"] == y["seed"]]
            if d:
                rows.append([f"{a} – {b}", len(d), span(d), span(dv, 2)])
    if rows:
        table(["Conditions", "Pairs of runs", "Between conditions", "Abs. difference in mean voxels"], rows)
    else:
        print("(no two VLM conditions share a seed here)\n")


def color(condition):
    return RANDOM_COLOR if condition == "random" else COLORS.get(condition, OTHER_COLOR)


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---" * len(header) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


# ── Figures ─────────────────────────────────────────────────────────────────

PANELS = [("voxels", "Voxels"), ("actuator_share", "Actuator share"), ("rigid", "Rigid voxels"),
          ("soft", "Soft voxels"), ("displacement_x", "Displacement x (voxels)"),
          ("path_length_x", "Path length x (voxels)"), ("hamming", "Mean pairwise Hamming (cells)"),
          ("distinct_bodies", "Distinct bodies"), ("rejection_rate", "Rejected attempts")]


def plot_traits(term, runs, stats, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5), sharex=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        for run in runs:
            rows = stats[run["name"]]
            g = [r["generation"] for r in rows]
            if key in TRAITS:
                y, sd = np.array([r[f"{key}_mean"] for r in rows]), np.array([r[f"{key}_sd"] for r in rows])
                if run["condition"] == "random":  # the random run's spread across its population, for scale
                    ax.fill_between(g, y - sd, y + sd, color=RANDOM_COLOR, alpha=0.15, linewidth=0)
            else:
                y = np.array([r[key] for r in rows], float)
            if key == "rejection_rate" and run["condition"] == "random":
                continue  # never rejects
            ax.plot(g, y, color=color(run["condition"]), linewidth=2,
                    linestyle="--" if run["condition"] == "random" else "-", label=labels[run["name"]])
        ax.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ae")
        ax.tick_params(colors="#52514e", labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Generation", fontsize=9, color="#52514e")
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"{term}: population mean per generation (grey band: random run's population ± 1 sd)",
                 fontsize=11, y=0.99, color="#0b0b0b")
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(names), frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def plot_pca(term, runs, labels, path):
    """PCA of the one-hot voxel types of every robot of every generation of these runs. Each run's population
    centroid traces a path from the shared generation 0; its last generation is shown as points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def onehot(b):
        return np.eye(5)[b].reshape(len(b), -1)

    pops = {run["name"]: [onehot(bodies(p)) for p in run["populations"]] for run in runs}
    everything = np.concatenate([x for ps in pops.values() for x in ps])
    mu = everything.mean(0)
    _, sv, vt = np.linalg.svd(everything - mu, full_matrices=False)
    explained = sv ** 2 / (sv ** 2).sum()
    proj = lambda x: (x - mu) @ vt[:2].T

    fig, ax = plt.subplots(figsize=(7, 6))
    for run in runs:
        c = color(run["condition"])
        centroids = np.array([proj(x).mean(0) for x in pops[run["name"]]])
        last = proj(pops[run["name"]][-1])
        ax.scatter(last[:, 0], last[:, 1], s=36, color=c, alpha=0.35, edgecolors="#fcfcfb", linewidths=1)
        ax.plot(centroids[:, 0], centroids[:, 1], color=c, linewidth=2,
                linestyle="--" if run["condition"] == "random" else "-", label=labels[run["name"]])
        ax.scatter(*centroids[-1], s=90, color=c, edgecolors="#fcfcfb", linewidths=2, zorder=3)
    ax.scatter(*centroids[0], s=90, marker="s", color="#0b0b0b", zorder=4, label="generation 0 (shared)")
    ax.set_xlabel(f"PC1 ({explained[0]:.0%})", fontsize=9, color="#52514e")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%})", fontsize=9, color="#52514e")
    ax.set_title(f"{term}: population centroid per generation; points = each run's last generation", fontsize=10,
                 loc="left", color="#0b0b0b")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories")
    ap.add_argument("--prefix", help="analyse every out/evolve/<prefix>_*")
    ap.add_argument("--out", type=Path, help="default out/analysis/<prefix>")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    paths = list(args.runs) + (sorted(EVOLVE.glob(f"{args.prefix}_*")) if args.prefix else [])
    paths = [p for p in paths if (p / "settings.json").exists()]
    if not paths:
        ap.error("no runs found")
    out = args.out or WORK / "out" / "analysis" / (args.prefix or "e02")
    out.mkdir(parents=True, exist_ok=True)

    # runs without a ga-seed sort first, so they are the ones found as the random or neutral reference of a seed
    rank = lambda r: (ORDER.index(r["condition"]) if r["condition"] in ORDER else len(ORDER), r["condition"], r["seed"],
                      -1 if r["ga_seed"] is None else r["ga_seed"])
    runs = list(map(load_run, paths))
    # the random judge never sees the term, so a term without random runs of its own borrows the other terms'
    # (one per seed and ga-seed), e.g. E02.2 adorably uses E02.1's beautifully random runs
    for term in sorted({r["term"] for r in runs if r["condition"] != "random"}):
        if any(r["term"] == term and r["condition"] == "random" for r in runs):
            continue
        borrowed = {}
        for r in runs:
            if r["condition"] == "random":
                borrowed.setdefault((r["seed"], r["ga_seed"]), {**r, "term": term})
        runs += borrowed.values()
    vlm_terms = {r["term"] for r in runs if r["condition"] != "random"}
    runs = sorted([r for r in runs if r["term"] in vlm_terms or not vlm_terms],
                  key=lambda r: (r["term"], *rank(r)))
    terms = sorted({r["term"] for r in runs})
    multi_seed = any(len({r["seed"] for r in runs if r["term"] == t and r["condition"] == c}) > 1
                     for t in terms for c in {r["condition"] for r in runs})
    labels = {r["name"]: label(r, multi_seed) for r in runs}
    stats = {r["name"]: per_generation(r) for r in runs}
    print(f"{len(runs)} runs: {', '.join(r['name'] for r in runs)}\n")

    # --- overview: completion, selection, runtime
    print("Per run. Rejected = attempts whose two screen orders disagree (tt, bb or unparsed). "
          "VLM time is the sum of call times, over judged generations.\n")
    rows = []
    for r in runs:
        st = stats[r["name"]]
        n_att, n_rej = sum(x["attempts"] for x in st), sum(x["rejected"] for x in st)
        ok = [c for c in r["calls"] if "error" not in c]
        secs = sum(c.get("seconds", 0) for c in r["calls"])
        judged = len({c["generation"] for c in r["calls"]})
        rows.append([r["name"], r["term"], labels[r["name"]], "yes" if r["finished"] else "**no**",
                     f"{len(r['populations'])}/{r['settings']['generations']}", n_att,
                     f"{n_rej} ({fmt(n_rej / n_att if n_att else np.nan)})",
                     sum(x["tt"] for x in st), sum(x["bb"] for x in st), sum(x["unparsed"] for x in st),
                     sum(x["gave_up"] for x in st), len(r["calls"]), len(r["calls"]) - len(ok),
                     fmt(secs / len(r["calls"]) if r["calls"] else np.nan, 1),
                     fmt(secs / 60 / judged if judged else np.nan, 1)])
    table(["Run", "Term", "Condition", "Finished", "Generations", "Attempts", "Rejected (share)", "top/top",
           "bottom/bottom", "Unparsed", "Gave up", "Calls", "Errors", "s/call", "VLM min/generation"], rows)

    for term in terms:
        tr = [r for r in runs if r["term"] == term]
        vlm_runs = [r for r in tr if r["condition"] != "random"]
        n_gen = max(len(r["populations"]) for r in tr)
        common = min(len(r["populations"]) for r in tr) - 1  # latest generation every run of this term has reached
        print(f"## {term}\n")
        for seed in sorted({r["seed"] for r in tr}):
            g0 = [r for r in tr if r["seed"] == seed]
            if any(bodies(r["populations"][0]).tolist() != bodies(g0[0]["populations"][0]).tolist() for r in g0):
                print(f"**Warning:** the seed-{seed} runs do not share generation 0.\n")

        # --- rejection rate over generations (rises as the population converges and pairs look alike?)
        if vlm_runs:
            print("Rejected share of attempts per generation (attempts in brackets). "
                  "The last generation is never judged.\n")
            table(["Generation"] + [labels[r["name"]] for r in vlm_runs],
                  [[g] + [f"{fmt(stats[r['name']][g]['rejection_rate'])} ({stats[r['name']][g]['attempts']})"
                          if g < len(stats[r["name"]]) else "–" for r in vlm_runs] for g in range(n_gen - 1)])

        # --- traits: generation 0 (shared) and the latest generation all runs have reached
        print(f"Traits: population mean ± sd in generation 0 (the same for every run with this seed) and in "
              f"generation {common}, the latest one every run has reached; Δ = mean minus the random run's.\n")
        rand = next((r for r in tr if r["condition"] == "random" and r["seed"] == tr[0]["seed"]), None)
        header = ["Trait", "gen 0"] + [f"{labels[r['name']]} gen {common}" for r in tr]
        if rand:
            header += [f"Δ {labels[r['name']]}" for r in vlm_runs]
        rows = []
        for k in TRAITS + ["hamming", "distinct_bodies", "cell_entropy"]:
            ms = lambda row: (f"{fmt(row[f'{k}_mean'])} ± {fmt(row[f'{k}_sd'])}" if k in TRAITS
                              else fmt(float(row[k])))
            val = lambda row: row[f"{k}_mean"] if k in TRAITS else float(row[k])
            cells = [k, ms(stats[tr[0]["name"]][0])] + [ms(stats[r["name"]][common]) for r in tr]
            if rand:
                cells += [f"{val(stats[r['name']][common]) - val(stats[rand['name']][common]):+.2f}" for r in vlm_runs]
            rows.append(cells)
        table(header, rows)

        # --- founder takeover: does one generation-0 robot's lineage take over, and is it the same in every run?
        print("Founder: the generation-0 robot nearest (Hamming over voxel types) to most of the last generation. "
              "Takeover: first generation in which it is nearest to at least half the population.\n")
        rows = []
        for r in tr:
            f, n, dist, first = founder_takeover(r)
            rows.append([labels[r["name"]], f, f"{n}/{len(r['populations'][-1])}", fmt(dist, 1),
                         first if first is not None else "–"])
        table(["Condition", "Founder (gen-0 id)", "Nearest to it", "Mean distance to it", "Takeover"], rows)

        # --- diversity over generations
        print("Diversity per generation: mean pairwise Hamming distance over the 49 voxel-type genes / "
              "distinct bodies (of the population size).\n")
        table(["Generation"] + [labels[r["name"]] for r in tr],
              [[g] + [f"{fmt(stats[r['name']][g]['hamming'], 1)} / {stats[r['name']][g]['distinct_bodies']}"
                      if g < len(stats[r["name"]]) else "–" for r in tr] for g in range(n_gen)])

        # --- separation in the latest common generation
        print(f"Generation {common}: mean Hamming distance between robots of two runs; the diagonal is within one "
              "run. Off-diagonal values near the diagonal mean the populations overlap.\n")
        last = {r["name"]: bodies(r["populations"][common]) for r in tr}
        table([""] + [labels[r["name"]] for r in tr],
              [[labels[a["name"]]] + [fmt(mean_hamming(last[a["name"]]) if a is b else
                                          mean_hamming(last[a["name"]], last[b["name"]]), 1) for b in tr]
               for a in tr])

        noise_reference(tr, stats, labels, common)

        # --- stated key criteria, as in E01
        if vlm_runs:
            print("Key criteria over all of a run's calls; JSD (bits) from the neutral run's distribution with "
                  "the same seed.\n")
            words = {r["name"]: collections.Counter(
                m.group(1).lower() for m in (CRITERION.search(c.get("text") or "") for c in r["calls"]) if m)
                for r in vlm_runs}
            rows = []
            for r in vlm_runs:
                texts = [c.get("text") or "" for c in r["calls"] if "error" not in c]
                ref = next((x for x in vlm_runs if x["condition"] == "neutral" and x["seed"] == r["seed"]), None)
                jsd = js_div(words[ref["name"]], words[r["name"]]) if ref and words[ref["name"]] and words[r["name"]] else np.nan
                rows.append([labels[r["name"]], ", ".join(f"{w} {c}" for w, c in words[r["name"]].most_common(5)),
                             f"{sum(words[r['name']].values())}/{len(texts)}", fmt(jsd),
                             fmt(np.mean([bool(CHILDISH.search(t)) for t in texts]) if texts else np.nan),
                             fmt(np.mean([t.count("!") for t in texts]) if texts else np.nan)])
            table(["Condition", "Key criteria (top 5)", "Criterion found", "JSD vs neutral",
                   "Replies with child words", "'!' per reply"], rows)

        if not args.no_plots:
            try:
                plot_traits(term, tr, stats, labels, out / f"traits_{term}.png")
                plot_pca(term, tr, labels, out / f"pca_{term}.png")
                print(f"figures: {out / f'traits_{term}.png'}, {out / f'pca_{term}.png'}\n")
            except ImportError:
                print("matplotlib is not installed, so no figures (`uv add matplotlib`)\n")

    # --- across terms: does each term evolve its own traits? Same condition and seed, different term.
    if len(terms) > 1:
        print("## Across terms\n")
        common = min(len(r["populations"]) for r in runs) - 1
        groups = collections.defaultdict(dict)
        for r in runs:
            groups[(r["condition"], r["seed"], r["ga_seed"])][r["term"]] = r
        groups = {k: v for k, v in groups.items() if len(v) > 1}
        print("Founder (generation-0 id) per term, with the takeover generation in brackets. The random judge never "
              "sees the term, so its runs should agree: a check, not a reference.\n")
        rows = []
        for (cond, seed, _), by_term in groups.items():
            cells = []
            for t in terms:
                if t not in by_term:
                    cells.append("–")
                    continue
                f, n, dist, first = founder_takeover(by_term[t])
                cells.append(f"{f} ({first if first is not None else '–'})")
            rows.append([label(next(iter(by_term.values())), multi_seed)] + cells)
        table(["Condition"] + terms, rows)

        print(f"Generation {common} (the latest every run has reached): mean Hamming distance between the populations "
              "of two terms for the same condition and seed; the diagonal is within one term. Off-diagonal values near "
              "the diagonal mean the terms evolved the same bodies.\n")
        for (cond, seed, _), by_term in groups.items():
            ts = [t for t in terms if t in by_term]
            bs = {t: bodies(by_term[t]["populations"][common]) for t in ts}
            print(f"**{label(by_term[ts[0]], multi_seed)}**\n")
            table([""] + ts, [[t] + [fmt(mean_hamming(bs[t]) if t == u else mean_hamming(bs[t], bs[u]), 1) for u in ts]
                              for t in ts])

        keys = ["voxels", "actuator_share", "rigid", "soft", "displacement_x"]
        print(f"Generation {common}: population mean per term, minus the random run's (same seed).\n")
        rows = []
        for (cond, seed, _), by_term in groups.items():
            if cond == "random":
                continue
            ref = next((stats[r["name"]][common] for r in runs if r["condition"] == "random" and r["seed"] == seed), None)
            for t in terms:
                if t in by_term:
                    s = stats[by_term[t]["name"]][common]
                    rows.append([label(by_term[t], multi_seed), t]
                                + [f"{s[f'{k}_mean'] - (ref[f'{k}_mean'] if ref else 0):+.2f}" for k in keys])
        table(["Condition", "Term"] + [f"Δ {k}" for k in keys], rows)

    flat = [row for r in runs for row in stats[r["name"]]]
    with open(out / "per_generation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(f"per-generation table: {out / 'per_generation.csv'}")


if __name__ == "__main__":
    main()
