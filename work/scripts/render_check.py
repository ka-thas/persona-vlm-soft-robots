"""Check thesis.sim and thesis.render against Miyazaki's code on one archived generation, and write a sample pair image.

1. sim.simulate() gives bit-identical point positions to Miyazaki's evaluate() loop (copied below without the viewer).
2. render.voxel_quads() puts every voxel's corners on the right points at t = 0.
3. Writes out/render_check/pair_<a>_<b>.png and the matching prompt for a look by eye.

usage: uv run python scripts/render_check.py [generation json] [--robots N]
default json: the full archive's weirdly / seed 100 / generation 49 (the Mac has only adorably_100/…_generation0.json)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from evogym import EvoSim, EvoWorld

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "work"))
sys.path.insert(0, str(REPO / "miyazaki" / "code"))
from lib import config, develop  # noqa: E402

from thesis import render, sim  # noqa: E402

EXP = "ADVERB_weirdly_SEED_100"
DEFAULT = REPO / "miyazaki" / f"{EXP}_results" / f"{EXP}_genotype" / f"{EXP}_generation49.json"
OUT = REPO / "work" / "out" / "render_check"


def miyazaki_poses(body, phases):
    """lib/evaluate.py's simulation loop, verbatim apart from the viewer, recording the robot's points every step."""
    world = EvoWorld.from_json(str(sim.ENVIRONMENT))
    world.add_from_array(name="robot", structure=body, x=config.POSITION[0], y=config.POSITION[1])
    s = EvoSim(world)
    s.reset()
    out = []
    Length = []
    for i in range(config.TIME):
        for j in range(s.get_dim_action_space('robot')):
            Length.append((math.sin(config.FLEQUENCY*i + phases[j])+1)/2 + 0.6)
        s.set_action('robot', np.array(Length))
        s.step()
        Length.clear()
        out.append(s.object_pos_at_time(s.get_time(), "robot"))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("generation", nargs="?", type=Path, default=DEFAULT)
ap.add_argument("--robots", type=int, default=30, help="how many robots of the generation to check")
args = ap.parse_args()

pop = json.load(open(args.generation))[: args.robots]
runs = []
for k, ind in enumerate(pop):
    body, phases = develop.develop(ind["genotype"])
    body = np.array(body)
    run = sim.simulate(body, phases)
    ref = miyazaki_poses(body, phases)
    for step, pos in zip(run.snapshot_steps, run.poses):
        assert np.array_equal(pos, ref[step]), f"robot {k}: poses differ from Miyazaki's at step {step}"
    assert np.array_equal(run.x, [p[0].mean() for p in ref]), f"robot {k}: x trajectory differs"
    # corners at t = 0: voxel (row, col) spans x0 + col .. +1, y0 + (h-1-row) .. +1
    world = EvoWorld.from_json(str(sim.ENVIRONMENT))
    world.add_from_array(name="robot", structure=body, x=sim.POSITION[0], y=sim.POSITION[1])
    s = EvoSim(world)
    s.reset()
    p0 = s.object_pos_at_time(0, "robot")
    voxels = [(r, c) for r in range(body.shape[0]) for c in range(body.shape[1]) if body[r, c]]
    for (r, c), idx in zip(voxels, run.quads):
        x, y = sim.POSITION[0] + c, sim.POSITION[1] + body.shape[0] - 1 - r
        assert np.allclose(p0[:, idx].T, [[x, y + 1], [x + 1, y + 1], [x + 1, y], [x, y]]), f"robot {k}: corners of voxel {r},{c}"
    runs.append(run)
print(f"{len(runs)} robots: poses bit-identical to Miyazaki's evaluate(), voxel corners correct")

a, b = 0, int(np.argmax([abs(r.x[-1] - r.x0) for r in runs]))  # robot 0 against the one that travels furthest
OUT.mkdir(parents=True, exist_ok=True)
render.pair(runs[a], runs[b]).save(OUT / f"pair_{a}_{b}.png")
(OUT / "prompt.txt").write_text(render.with_description(config.PROMPT))
print(f"wrote {OUT / f'pair_{a}_{b}.png'} (robot {b} travels {runs[b].x[-1] - runs[b].x0:+.1f} voxels) and prompt.txt")
