"""Simulate one robot with Miyazaki's physics and controller and keep what the renderer and the GA need.

Same world, start position, step count and actuation as Miyazaki's lib/evaluate.py, so archived genotypes
re-simulate to the archived poses. Frequency and amplitude are arguments (scalars or one value per actuator)
so they can become genes later; the defaults are Miyazaki's fixed values.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from evogym import EvoSim, EvoWorld

from thesis.render import voxel_quads

REPO = Path(__file__).resolve().parents[2]
ENVIRONMENT = REPO / "miyazaki" / "code" / "my_environment200.json"  # flat ground, 200 voxels wide
POSITION = (54, 1)                 # robot's bottom-left voxel at the start
STEPS = 600
SNAPSHOT_STEPS = (0, 200, 400, 590)  # frames 0, 2 s, 4 s and the last one of Miyazaki's 10 fps MP4
FREQUENCY = math.pi / 30           # rad per step: one actuation cycle every 60 steps
LENGTH_MIN, LENGTH_SPAN = 0.6, 1.0  # actuator target length swings over [min, min + span] (Miyazaki: (sin+1)/2 + 0.6)


@dataclass
class Run:
    body: np.ndarray        # (h, w) voxel types, row 0 = top
    quads: list             # corner point indices per voxel, see render.voxel_quads
    poses: list             # (2, n_points) point positions at each snapshot step
    snapshot_steps: tuple
    x: np.ndarray           # mean x of the robot's points after every step, in voxels
    x0: float               # mean x at the start, before the first step


def simulate(body, phases, frequency=FREQUENCY, length_min=LENGTH_MIN, length_span=LENGTH_SPAN,
             steps=STEPS, snapshot_steps=SNAPSHOT_STEPS, environment=ENVIRONMENT, position=POSITION):
    """Run the robot for `steps` steps and record its points at `snapshot_steps` (after that step, as Miyazaki renders).

    `phases` has one value per actuator, in EvoGym's actuator order. `frequency`, `length_min` and `length_span`
    apply to all actuators or give one value per actuator.
    """
    body = np.asarray(body)
    world = EvoWorld.from_json(str(environment))
    world.add_from_array(name="robot", structure=body, x=position[0], y=position[1])
    sim = EvoSim(world)
    sim.reset()
    quads = voxel_quads(body)
    n_points = sim.object_pos_at_time(0, "robot").shape[1]
    if 1 + max(max(q) for q in quads) != n_points:
        raise RuntimeError(f"voxel_quads found {1 + max(max(q) for q in quads)} points, EvoGym has {n_points}")
    n_act = sim.get_dim_action_space("robot")
    if len(phases) != n_act:
        raise ValueError(f"need one phase per actuator ({n_act}), got {len(phases)}")
    freq, lo, span = (np.broadcast_to(np.asarray(v, dtype=float), (n_act,)) for v in (frequency, length_min, length_span))
    # math.sin and this exact expression keep archived genotypes bit-identical to Miyazaki's evaluate()
    target = lambda i: np.array([(math.sin(freq[j] * i + phases[j]) + 1) / 2 * span[j] + lo[j] for j in range(n_act)])

    x0 = sim.object_pos_at_time(0, "robot")[0].mean()
    poses, x = [], np.empty(steps)
    for i in range(steps):
        sim.set_action("robot", target(i))
        sim.step()
        pos = sim.object_pos_at_time(sim.get_time(), "robot")
        x[i] = pos[0].mean()
        if i in snapshot_steps:
            poses.append(pos)
    return Run(body, quads, poses, tuple(snapshot_steps), x, x0)
