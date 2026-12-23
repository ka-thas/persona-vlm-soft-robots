"""AROB paper Fig. 3: four-frame strips of generation-0 and final (generation 19) robots, adorably seed 100, as vectors.

    python scripts/arob_fig_robots.py simulate <evolve dir>   # Linux only: re-simulate, check, save the poses
    python scripts/arob_fig_robots.py draw                    # anywhere: draw the PDF from the saved poses

Same geometry as the judge's input (thesis/render.py, default camera). The robots are the first four per population
in the E02.3 stage-1 comparisons.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from thesis import render  # noqa: E402

OUT = WORK / "paper/arob/figures/fig-robots.pdf"
POSES = WORK / "paper/arob/fig-robots-poses.json"
ROWS = [  # label, run, generation, robot ids; random selection ignores the term, so its run is E02.1's
    ("Gen. 0", "E02.2_adorably_neutral_s100", 0, [27, 15, 10, 19]),
    ("Neutral", "E02.2_adorably_neutral_s100", 19, [20, 27, 29, 10]),
    ("Child-4", "E02.2_adorably_child-4_s100", 19, [13, 14, 1, 6]),
    ("Engineer-4", "E02.2_adorably_engineer-4_s100", 19, [29, 15, 17, 5]),
    ("Random", "E02.1_beautifully_random_s100", 19, [24, 4, 6, 15]),
]


def simulate(evolve):
    from thesis import genome, sim
    rows = []
    for label, run, gen, ids in ROWS:
        saved = {r["id"]: r for r in json.loads((evolve / run / f"generations/gen_{gen:03d}.json").read_text())}
        strips = []
        for i in ids:
            g = genome.Genome(saved[i]["genotype"])
            r = sim.simulate(g.body, g.actuator_phases)
            if abs(float(r.x[-1] - r.x0) - saved[i]["displacement_x"]) > 1e-6:
                raise RuntimeError(f"{run} gen {gen} id {i}: displacement differs from the saved value")
            strips.append(dict(id=i, quads=r.quads, poses=[np.round(p, 5).tolist() for p in r.poses]))
        rows.append(dict(label=label, run=run, generation=gen, strips=strips))
    POSES.write_text(json.dumps(rows, default=int))
    print("wrote", POSES)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "pdf.fonttype": 42})

    cam = render.Camera()
    rgb = lambda c: tuple(v / 255 for v in c)
    rows = json.loads(POSES.read_text())
    px, gap = cam.frame_px, 4
    n = len(rows[0]["strips"])
    w, h = 4 * (px + gap) + gap, px + 2 * gap
    s, gy = px / cam.view, cam.ground_row * px
    fig, axes = plt.subplots(len(rows), n, figsize=(6.69, 2.37),
                             gridspec_kw=dict(wspace=0.04, hspace=0.12, left=0.105, right=0.995, top=0.995, bottom=0.005))
    for r, row in enumerate(rows):
        for ax, st in zip(axes[r], row["strips"]):
            ax.set(xlim=(0, w), ylim=(h, 0), aspect="equal")
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0), w, h, color="black", lw=0))
            for k, pose in enumerate(np.array(p) for p in st["poses"]):
                x0, cx = gap + k * (px + gap), pose[0].mean()
                X = lambda x: x0 + (x - cx) * s + px / 2
                Y = lambda y: gap + gy - (y - 1.0) * s
                box = Rectangle((x0, gap), px, px, color=rgb(cam.background), lw=0)
                ax.add_patch(box)
                ax.add_patch(Rectangle((x0, gap + gy), px, px - gy, color=rgb(cam.ground_color), lw=0))
                for t in np.arange(math.ceil((cx - cam.view / 2) / cam.tick) * cam.tick, cx + cam.view / 2, cam.tick):
                    ax.add_patch(Rectangle((X(t) - 0.5, gap + gy), 1, px - gy, color=rgb(cam.tick_color), lw=0,
                                           clip_path=box))
                # a hairline in the fill colour hides the seams between neighbouring voxels
                body = PolyCollection([[(X(pose[0, i]), Y(pose[1, i])) for i in q] for q in st["quads"]],
                                      facecolor=rgb(cam.robot_color), edgecolor=rgb(cam.robot_color), lw=0.2)
                ax.add_collection(body)
                body.set_clip_path(box)
        box = axes[r, 0].get_position()
        fig.text(0.097, (box.y0 + box.y1) / 2, row["label"], ha="right", va="center", fontsize=8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    simulate(Path(sys.argv[2])) if sys.argv[1] == "simulate" else draw()
