"""Smoke test: re-simulate one archived robot (weirdly, seed 100, gen 49, id 0) with Miyazaki's unmodified evaluate()."""
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = REPO / "miyazaki" / "code"
OUT = REPO / "work" / "out" / "smoke"
EXP = "ADVERB_weirdly_SEED_100"
GEN = 49
RID = 0

sys.path.insert(0, str(CODE))
from lib import config  # noqa: E402

# config derives these names at import time from its hard-coded ADVERB/SEED, so override them directly
config.ADVERB, config.SEED, config.EXPERIMENT_ID = "weirdly", 100, EXP
config.DIR_EXPERIMENT = f"{EXP}_results"
config.DIR_GIF = f"{EXP}_gifFiles"
config.DIR_MP4 = f"{EXP}_mp4Files"

# evaluate() writes to paths relative to cwd and reads the environment JSON from cwd
mp4_dir = OUT / f"results/{EXP}_results/{EXP}_mp4Files/{EXP}_generation{GEN}"
mp4_dir.mkdir(parents=True, exist_ok=True)
(OUT / f"results/{EXP}_results/{EXP}_gifFiles/{EXP}_generation{GEN}").mkdir(parents=True, exist_ok=True)
shutil.copy(CODE / config.ENVIRONMENT, OUT)
os.chdir(OUT)

from lib import evaluate, robot_agent  # noqa: E402

pop = json.load(open(REPO / "miyazaki" / f"{EXP}_results" / f"{EXP}_genotype" / f"{EXP}_generation{GEN}.json"))
robot = robot_agent.robot_agent(pop[RID]["genotype"])
robot.id = RID
dx, dy = evaluate.evaluate(robot, GEN)
print(f"moved x={dx:.3f} y={dy:.3f}")
print("mp4:", mp4_dir / f"{EXP}_id{RID}.mp4")
