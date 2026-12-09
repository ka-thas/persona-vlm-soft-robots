"""Render every robot of a saved generation, e.g. the final one, which the GA never judges and so never draws.

    uv run python scripts/render_generation.py out/evolve/smoke_vlm                  # last saved generation
    uv run python scripts/render_generation.py out/evolve/smoke_vlm --generation 0 1

Re-simulates each genotype from generations/gen_XXX.json with the run's camera (settings.json), so the strips look
exactly like the rows the VLM was shown. Writes robots/gen_XXX/idNN.png (one strip per robot) and robots/gen_XXX.png
(all strips in a labelled grid, ordered by id).
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from thesis import genome, render, sim  # noqa: E402

COLUMNS = 3
LABEL_PX = 16


def camera_of(run_dir):
    saved = json.loads((run_dir / "settings.json").read_text())["settings"]["camera"]
    return render.Camera(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})


def render_generation(run_dir, generation, camera):
    rows = json.loads((run_dir / "generations" / f"gen_{generation:03d}.json").read_text())
    out = run_dir / "robots" / f"gen_{generation:03d}"
    out.mkdir(parents=True, exist_ok=True)
    strips = []
    for row in rows:
        g = genome.Genome(row["genotype"])
        run = sim.simulate(g.body, g.actuator_phases)
        moved = float(run.x[-1] - run.x0)
        if abs(moved - row["displacement_x"]) > 1e-6:  # the simulation is deterministic, so this means a mismatch
            raise RuntimeError(f"gen {generation} id {row['id']}: displacement {moved} != saved {row['displacement_x']}")
        strip = render.strip(run, camera)
        strip.save(out / f"id{row['id']:02d}.png")
        strips.append((row["id"], strip))

    w, h = strips[0][1].size
    n_rows = -(-len(strips) // COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * (w + 10), n_rows * (h + LABEL_PX + 10)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for k, (rid, strip) in enumerate(strips):
        x, y = (k % COLUMNS) * (w + 10), (k // COLUMNS) * (h + LABEL_PX + 10)
        draw.text((x + 2, y + 2), f"id {rid}", fill=(0, 0, 0))
        sheet.paste(strip, (x, y + LABEL_PX))
    sheet.save(run_dir / "robots" / f"gen_{generation:03d}.png")
    print(f"gen {generation}: {len(strips)} robots -> {out}")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run_dir", type=Path)
ap.add_argument("--generation", type=int, nargs="+", help="default: the last saved generation")
args = ap.parse_args()

saved = sorted(int(p.stem.split("_")[1]) for p in (args.run_dir / "generations").glob("gen_*.json"))
camera = camera_of(args.run_dir)
for generation in args.generation or saved[-1:]:
    render_generation(args.run_dir, generation, camera)
