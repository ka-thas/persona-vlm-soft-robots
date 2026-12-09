"""Setup diagrams for E02.2 (persona GA runs), E02.3 (cross-evaluation) and GA selection as SVG.

    .venv/bin/python scripts/e02_setup_diagrams.py --pair <a pair image from a GA run> --out out/analysis/diagrams

The pair image is embedded so the E02.2 figure shows what the judge sees, e.g.
E02.2_adorably_child-3_s100/images/gen_000/t00_try000_order0.png.
"""

import argparse
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e02_analyze import COLORS, RANDOM_COLOR  # noqa: E402

INK, SEC, MUTED, LINE, CARD, BG = "#0b0b0b", "#52514e", "#8a8985", "#b5b4ae", "#f3f2ee", "#fcfcfb"
ROBOT = "#e0302a"
FONT = "-apple-system, 'Helvetica Neue', Arial, sans-serif"
STORIES = ["child-3", "child-4", "adult-1", "adult-2", "artist-1", "artist-2", "engineer-3", "engineer-4"]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, weight=400, fill=INK, anchor="start", italic=False):
        style = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{style}>{esc(s)}</text>')

    def rect(self, x, y, w, h, fill=CARD, stroke="none", rx=8, width=1, dash=None, opacity=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{width}" opacity="{opacity}"{d}/>')

    def arrow(self, d, color=SEC, width=1.6):
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" marker-end="url(#head)"/>')

    def chip(self, x, y, label, color, size=12, faded=False):
        """A colour swatch with its label; y is the text baseline. Returns the x after the label."""
        self.rect(x, y - 10, 12, 12, fill=color, rx=3, opacity=0.45 if faded else 1)
        self.text(x + 17, y, label, size=size, fill=INK)
        return x + 17 + len(label) * size * 0.56 + 16

    def step(self, x, y, n):
        self.add(f'<circle cx="{x}" cy="{y - 4}" r="9" fill="{INK}"/>')
        self.text(x, y, str(n), size=11, weight=700, fill=BG, anchor="middle")

    def save(self, path, title):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" font-family="{FONT}">'
                f'<title>{esc(title)}</title>'
                f'<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{SEC}"/></marker></defs>'
                f'<rect width="100%" height="100%" fill="{BG}"/>')
        path.write_text(head + "\n".join(self.parts) + "</svg>\n")


def color(c):
    return RANDOM_COLOR if c == "random" else COLORS.get(c, COLORS["neutral"] if c.startswith("neutral") else INK)


def e02_2(pair_png, path):
    s = Svg(1000, 610)
    s.text(24, 36, "E02.2 setup", size=20, weight=700)
    s.text(24, 60, "One GA run per condition × seed × term: 30 robots, 20 generations, Gemma 4 12B as the judge "
                   "(temperature 0, prompt v1).", size=13, fill=SEC)

    top, h = 86, 400
    # generation 0
    s.rect(24, top, 190, h)
    s.text(40, top + 26, "Generation 0", size=14, weight=700)
    for i in range(30):
        r, c = divmod(i, 5)
        s.rect(44 + c * 30, top + 44 + r * 30, 22, 22, fill=ROBOT, rx=3, opacity=0.85)
    for i, line in enumerate(["30 random robots,", "fixed by the seed", "(100, 200, …, 500).", "",
                              "Every run of a seed", "starts from the same 30."]):
        s.text(40, top + 248 + i * 18, line, size=12, fill=SEC)
    s.arrow(f"M214,{top + h / 2} H246")

    # conditions
    x0 = 252
    s.rect(x0, top, 290, h)
    s.text(x0 + 16, top + 26, "Conditions per seed (judges)", size=14, weight=700)
    s.text(x0 + 16, top + 54, "8 story personas (life stories)", size=12, weight=600, fill=SEC)
    for i in range(4):
        for j in range(2):
            name = STORIES[2 * i + j]
            s.chip(x0 + 16 + j * 132, top + 78 + i * 22, name, color(name))
    s.text(x0 + 16, top + 188, "No story", size=12, weight=600, fill=SEC)
    s.chip(x0 + 16, top + 210, "neutral", color("neutral"))
    s.text(x0 + 16, top + 246, "Noise reference", size=12, weight=600, fill=SEC)
    s.chip(x0 + 16, top + 268, "neutral ga1", color("neutral"), faded=True)
    s.chip(x0 + 148, top + 268, "neutral ga2", color("neutral"), faded=True)
    s.text(x0 + 16, top + 288, "neutral again, other GA random draws", size=11.5, fill=MUTED)
    s.text(x0 + 16, top + 322, "Baseline", size=12, weight=600, fill=SEC)
    s.chip(x0 + 16, top + 344, "random", color("random"))
    s.text(x0 + 16, top + 364, "picks a winner at random, never sees", size=11.5, fill=MUTED)
    s.text(x0 + 16, top + 380, "the term; reused from E02.1", size=11.5, fill=MUTED)
    s.arrow(f"M{x0 + 290},{top + h / 2} H{x0 + 320}")

    # one generation
    x1, w1 = 578, 398
    s.rect(x1, top, w1, h)
    s.text(x1 + 16, top + 26, "One generation (×20)", size=14, weight=700)
    y = top + 56
    s.step(x1 + 26, y, 1)
    s.text(x1 + 44, y, "Simulate every robot (EvoGym), keep 4 frames", size=12.5)
    y += 28
    s.step(x1 + 26, y, 2)
    s.text(x1 + 44, y, "Draw two robots; stack their frames into one image", size=12.5)
    data = base64.b64encode(pair_png.read_bytes()).decode()
    s.add(f'<image x="{x1 + 44}" y="{y + 10}" width="206" height="120" href="data:image/png;base64,{data}"/>')
    s.text(x1 + 260, y + 42, "top row: A", size=12, fill=SEC)
    s.text(x1 + 260, y + 104, "bottom row: B", size=12, fill=SEC)
    y += 154
    s.step(x1 + 26, y, 3)
    s.text(x1 + 44, y, "Ask the judge twice: A on top, then B on top", size=12.5)
    s.text(x1 + 44, y + 17, "persona story + “Which sequence moves more", size=11.5, fill=SEC)
    s.text(x1 + 44, y + 32, "adorably — the top row or the bottom row?”", size=11.5, fill=SEC)
    y += 58
    s.step(x1 + 26, y, 4)
    s.text(x1 + 44, y, "Both answers pick the same robot → it is a parent", size=12.5)
    s.text(x1 + 44, y + 17, "otherwise draw a new pair (often half the pairs or more)", size=11.5, fill=SEC)
    y += 42
    s.step(x1 + 26, y, 5)
    s.text(x1 + 44, y, "30 parents → crossover (5%), mutation (1% per gene)", size=12.5)
    s.text(x1 + 44, y + 17, "→ 30 children replace the population", size=11.5, fill=SEC)
    s.arrow(f"M{x1 + w1 - 30},{y + 12} H{x1 + w1 - 14} V{top + 52} H{x1 + w1 - 30}")

    # totals
    yb = top + h + 16
    s.rect(24, yb, 952, 92)
    s.text(40, yb + 28, "× 2 terms (adorably, naturally) × 5 seeds", size=14, weight=700)
    s.text(40, yb + 50, "Per term: 11 judge conditions × 5 seeds = 55 runs. The 5 random runs are shared by both "
                        "terms, so 115 runs in all.", size=12.5, fill=SEC)
    s.text(40, yb + 70, "Output: the generation-19 population of every run. E02.3 cross-evaluates the adorably "
                        "populations.", size=12.5, fill=SEC)
    s.save(path, "E02.2 setup")


def e02_3(path):
    s = Svg(1000, 750)
    s.text(24, 36, "E02.3 setup", size=20, weight=700)
    s.text(24, 60, "Every persona judges every persona's evolved robots: the generation-19 adorably populations "
                   "of E02.2, seeds 100–500.", size=13, fill=SEC)
    s.text(24, 78, "Same model, prompt and term as the selection. Robots are re-simulated from their saved genotypes "
                   "and shown as 4-frame strips.", size=13, fill=SEC)

    # populations
    top = 98
    s.rect(24, top, 952, 94)
    s.text(40, top + 26, "Per seed: 12 evolved populations and generation 0", size=14, weight=700)
    x = 40
    for name in STORIES + ["neutral"]:
        x = s.chip(x, top + 52, name, color(name))
    s.text(x - 4, top + 52, "← also the 9 judges", size=12, fill=MUTED)
    x = 40
    for name, faded in [("neutral ga1", True), ("neutral ga2", True), ("random", False)]:
        x = s.chip(x, top + 76, name, color(name), faded=faded)
    s.rect(x, top + 66, 12, 12, fill=ROBOT, rx=3, opacity=0.85)
    s.text(x + 17, top + 76, "generation 0 (the shared start)", size=12)

    # stage 1
    y0, h = top + 112, 506
    s.rect(24, y0, 468, h)
    s.text(40, y0 + 26, "Stage 1: evolved robot vs generation 0", size=14, weight=700)
    s.text(40, y0 + 44, "run E02.3, 21,600 calls", size=12, fill=MUTED)
    # pair schematic
    s.rect(40, y0 + 62, 150, 40, fill=BG, stroke=LINE, rx=6)
    s.text(115, y0 + 80, "robot i of", size=12, anchor="middle")
    s.text(115, y0 + 95, "population P", size=12, anchor="middle")
    s.text(212, y0 + 87, "vs", size=12, weight=700, fill=SEC, anchor="middle")
    s.rect(234, y0 + 62, 150, 40, fill=BG, stroke=LINE, rx=6)
    s.text(309, y0 + 80, "generation-0", size=12, anchor="middle")
    s.text(309, y0 + 95, "robot i", size=12, anchor="middle")
    for i, line in enumerate([
            "20 robots per population; robot i of every population meets",
            "the same generation-0 robot i, so judges and populations",
            "are compared on the same opponents.",
            "All 9 judges judge every pair, in both screen orders.",
            "Score: 1 if both pick the evolved robot, 0 if both pick",
            "generation 0, 0.5 if the two answers disagree."]):
        s.text(40, y0 + 128 + i * 18 + (8 if i >= 3 else 0) + (8 if i >= 4 else 0), line, size=12.5,
               fill=INK if i in (3,) else SEC)
    # W matrix
    gx, gy, cs = 112, y0 + 316, 15
    s.text(40, gy - 30, "Win rate W[judge (row), population (column)]", size=12.5, weight=600)
    s.text(gx, gy - 12, "populations (12)", size=11, fill=MUTED)
    own_r, own_c = 1, 1  # child-4 as the example
    for r in range(9):
        for c in range(12):
            fill = "#e4e3df"
            if c == own_c and r < 8:
                fill = "#bcd5f3"
            if r == own_r and c < 8:
                fill = "#f5d0bd"
            if r == own_r and c == own_c:
                fill = INK
            s.rect(gx + c * cs, gy + r * cs, cs - 2, cs - 2, fill=fill, rx=2)
    for r, name in enumerate(STORIES + ["neutral"]):
        s.text(gx - 6, gy + r * cs + 11, name, size=9.5, fill=SEC, anchor="end")
    ax = gx + 12 * cs + 18
    s.rect(ax, gy + 2, 11, 11, fill=INK, rx=2)
    s.text(ax + 18, gy + 12, "own population (child-4 here)", size=11.5)
    s.rect(ax, gy + 30, 11, 11, fill="#bcd5f3", rx=2)
    s.text(ax + 18, gy + 40, "D (claim A): own cell minus", size=11.5)
    s.text(ax + 18, gy + 55, "the other story judges", size=11.5, fill=SEC)
    s.text(ax + 18, gy + 70, "on the same population", size=11.5, fill=SEC)
    s.rect(ax, gy + 88, 11, 11, fill="#f5d0bd", rx=2)
    s.text(ax + 18, gy + 98, "B (claim B): own cell minus", size=11.5)
    s.text(ax + 18, gy + 113, "this judge on the other", size=11.5, fill=SEC)
    s.text(ax + 18, gy + 128, "story populations", size=11.5, fill=SEC)
    s.text(40, gy + 9 * cs + 26, "D_int: D after also removing each judge's general leniency.", size=12, fill=SEC)

    # stage 2
    x2 = 508
    s.rect(x2, y0, 468, h)
    s.text(x2 + 16, y0 + 26, "Stage 2: head to head", size=14, weight=700)
    s.text(x2 + 16, y0 + 44, "run E02.3_h2h, 5,400 calls", size=12, fill=MUTED)
    s.rect(x2 + 16, y0 + 62, 150, 40, fill=BG, stroke=LINE, rx=6)
    s.text(x2 + 91, y0 + 80, "robot of", size=12, anchor="middle")
    s.text(x2 + 91, y0 + 95, "population P", size=12, anchor="middle")
    s.text(x2 + 188, y0 + 87, "vs", size=12, weight=700, fill=SEC, anchor="middle")
    s.rect(x2 + 210, y0 + 62, 150, 40, fill=BG, stroke=LINE, rx=6)
    s.text(x2 + 285, y0 + 80, "robot of", size=12, anchor="middle")
    s.text(x2 + 285, y0 + 95, "population Q", size=12, anchor="middle")
    s.text(x2 + 16, y0 + 128, "Same seed, 10 robot pairs per population pair; only the", size=12.5, fill=SEC)
    s.text(x2 + 16, y0 + 146, "two owners (and neutral) judge.", size=12.5, fill=SEC)
    s.text(x2 + 16, y0 + 180, "Population pairs per seed (22)", size=12.5, weight=600)
    rows = [("8", "each story vs neutral", "the two owners"),
            ("4", "within type: child-3 vs child-4, …", "owners + neutral"),
            ("8", "child vs adult, engineer vs artist", "owners + neutral"),
            ("2", "null: neutral vs neutral ga1, ga2", "neutral")]
    s.text(x2 + 16, y0 + 204, "n", size=11, fill=MUTED)
    s.text(x2 + 40, y0 + 204, "pairs", size=11, fill=MUTED)
    s.text(x2 + 330, y0 + 204, "judges", size=11, fill=MUTED)
    for i, (n, what, judges) in enumerate(rows):
        yy = y0 + 226 + i * 22
        s.add(f'<line x1="{x2 + 16}" x2="{x2 + 452}" y1="{yy - 16}" y2="{yy - 16}" stroke="#e4e3df"/>')
        s.text(x2 + 16, yy, n, size=12.5, weight=600)
        s.text(x2 + 40, yy, what, size=12.5)
        s.text(x2 + 330, yy, judges, size=12.5, fill=SEC)
    # owner contrast schematic
    yc = y0 + 340
    s.text(x2 + 16, yc, "Owner contrast, e.g. child-3 vs child-4", size=12.5, weight=600)
    s.chip(x2 + 16, yc + 30, "child-3 judges", color("child-3"))
    s.chip(x2 + 16, yc + 54, "child-4 judges", color("child-4"))
    s.text(x2 + 150, yc + 30, "→ win rate of child-3's robots", size=12, fill=SEC)
    s.text(x2 + 150, yc + 54, "→ win rate of child-3's robots", size=12, fill=SEC)
    s.text(x2 + 16, yc + 84, "contrast = first minus second; > 0 means each owner", size=12, fill=SEC)
    s.text(x2 + 16, yc + 100, "favours its own robots. The null pairs should give 0.5.", size=12, fill=SEC)

    yb = y0 + h + 24
    s.text(24, yb, "Pairs are fixed by a sample seed and identical for every judge (paired design). CIs: "
                       "bootstrap over seeds, then robots.", size=12, fill=MUTED)
    s.save(path, "E02.3 setup")


def ga_selection(path):
    """One generation of the GA (thesis/ga.py): tournaments with the VLM judge, then breeding."""
    s = Svg(1000, 660)
    s.text(24, 36, "GA selection", size=20, weight=700)
    s.text(24, 60, "Miyazaki's GA as run in E02 (thesis/ga.py): every parent is chosen by a tournament the VLM judges, "
                   "and the children replace the population.", size=13, fill=SEC)
    top, h = 86, 440

    # population
    s.rect(24, top, 200, h)
    s.text(40, top + 26, "Population", size=14, weight=700)
    for i in range(30):
        r, c = divmod(i, 5)
        s.rect(46 + c * 30, top + 44 + r * 30, 22, 22, fill=ROBOT, rx=3, opacity=0.85)
    for i, line in enumerate(["30 robots. Each is", "simulated once (EvoGym,", "600 steps) and shown", "as 4 frames.", "",
                              "Generation 0 is random", "and fixed by the seed."]):
        s.text(40, top + 248 + i * 18, line, size=12, fill=SEC)
    s.arrow(f"M224,{top + h / 2} H246")

    # one tournament
    x1, w1 = 252, 420
    s.rect(x1, top, w1, h)
    s.text(x1 + 16, top + 26, "Tournament (×30 per generation)", size=14, weight=700)
    y = top + 58
    s.step(x1 + 26, y, 1)
    s.text(x1 + 44, y, "Draw two different robots, A and B, at random", size=12.5)
    y = top + 92
    s.step(x1 + 26, y, 2)
    s.text(x1 + 44, y, "Render the pair in both row orders", size=12.5)
    for k, (label, rows) in enumerate([("order 0: A on top", "AB"), ("order 1: B on top", "BA")]):
        bx, by = x1 + 44 + k * 176, y + 14
        s.rect(bx, by, 156, 72, fill=BG, stroke=LINE, rx=6)
        for r, name in enumerate(rows):
            s.text(bx + 12, by + 26 + r * 30, name, size=12, weight=700, fill=SEC)
            for f in range(4):
                s.rect(bx + 30 + f * 30, by + 10 + r * 30, 22, 22, fill=ROBOT, rx=3,
                       opacity=0.85 if name == "A" else 0.4)
        s.text(bx, by + 92, label, size=11.5, fill=SEC)
    y = top + 226
    s.step(x1 + 26, y, 3)
    s.text(x1 + 44, y, "Ask the judge once per image: “top” or “bottom”?", size=12.5)
    s.text(x1 + 44, y + 17, "prompt: persona + term + image description;", size=11.5, fill=SEC)
    s.text(x1 + 44, y + 32, "the answer is the last quoted word of the reply", size=11.5, fill=SEC)
    y = top + 290
    s.step(x1 + 26, y, 4)
    s.text(x1 + 44, y, "Compare the two answers", size=12.5)
    cols = [x1 + 44, x1 + 124, x1 + 204]
    for c, head in zip(cols, ["order 0", "order 1", "result"]):
        s.text(c, y + 22, head, size=11, fill=MUTED)
    outcomes = [("top", "bottom", "A wins → parent", INK), ("bottom", "top", "B wins → parent", INK),
                ("top", "top", "inconsistent", ROBOT), ("bottom", "bottom", "inconsistent", ROBOT)]
    for i, (a0, a1, result, fill) in enumerate(outcomes):
        yy = y + 42 + i * 18
        s.text(cols[0], yy, a0, size=12)
        s.text(cols[1], yy, a1, size=12)
        s.text(cols[2], yy, result, size=12, weight=600, fill=fill)
    s.text(x1 + 44, y + 128, "Inconsistent or unparsed: draw a new pair (back to 1). After 101", size=11.5, fill=SEC)
    s.text(x1 + 44, y + 143, "attempts, take a robot of the last pair at random.", size=11.5, fill=SEC)
    # retry loop from the inconsistent rows back to step 1
    s.arrow(f"M{x1 + 40},{y + 70} H{x1 + 10} V{top + 54} H{x1 + 15}", color=ROBOT, width=1.4)
    s.arrow(f"M{x1 + w1 - 64},{y + 51} H{x1 + w1 + 14} V{top + 54} H{x1 + w1 + 43}")

    # breeding
    x2, w2 = 700, 276
    s.rect(x2, top, w2, h)
    s.text(x2 + 16, top + 26, "Breeding (×15 per generation)", size=14, weight=700)
    y = top + 58
    s.step(x2 + 26, y, 5)
    s.text(x2 + 44, y, "Two tournaments give two parents", size=12.5)
    y = top + 92
    s.step(x2 + 26, y, 6)
    s.text(x2 + 44, y, "Crossover with p = 0.05: cut the", size=12.5)
    s.text(x2 + 44, y + 17, "98 genes at one point, swap the tails", size=11.5, fill=SEC)
    cut = x2 + 44 + 124
    for r, (head, tail) in enumerate([(SEC, "#d4d3ce"), ("#d4d3ce", SEC)]):
        by = y + 32 + r * 18
        s.rect(x2 + 44, by, 124, 11, fill=head, rx=2)
        s.rect(cut + 2, by, 74, 11, fill=tail, rx=2)
    s.add(f'<line x1="{cut + 1}" x2="{cut + 1}" y1="{y + 27}" y2="{y + 66}" stroke="{ROBOT}" stroke-width="1.4" '
          f'stroke-dasharray="3 2"/>')
    y = top + 190
    s.step(x2 + 26, y, 7)
    s.text(x2 + 44, y, "Mutation: each gene changes with", size=12.5)
    s.text(x2 + 44, y + 17, "p = 0.01 to another value", size=11.5, fill=SEC)
    y = top + 240
    s.step(x2 + 26, y, 8)
    s.text(x2 + 44, y, "Repair: re-mutate body genes until", size=12.5)
    s.text(x2 + 44, y + 17, "connected and with an actuator", size=11.5, fill=SEC)
    y = top + 290
    s.step(x2 + 26, y, 9)
    s.text(x2 + 44, y, "Two children", size=12.5)
    for i, line in enumerate(["30 children replace the whole", "population: no elitism. Parents can",
                              "win several tournaments."]):
        s.text(x2 + 16, top + 340 + i * 18, line, size=12, fill=SEC)

    # next generation loop
    yl = top + h + 22
    s.add(f'<path d="M{x2 + w2 / 2},{top + h} V{yl} H124" fill="none" stroke="{SEC}" stroke-width="1.6"/>')
    s.arrow(f"M124,{yl} V{top + h + 2}")
    s.text(x1 + w1 / 2, yl - 6, "next generation (×20 in E02)", size=12, fill=SEC, anchor="middle")

    yb = yl + 18
    s.rect(24, yb, 952, 66)
    s.text(40, yb + 26, "Logged: every judge call (calls.jsonl) and every attempt, rejected ones included "
                        "(tournaments.jsonl).", size=12.5, fill=SEC)
    s.text(40, yb + 46, "The random baseline replaces steps 2–4 with a fair coin: always consistent, no images. "
                        "The last generation is never judged.", size=12.5, fill=SEC)
    s.save(path, "GA selection")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    e02_2(args.pair, args.out / "E02.2 setup.svg")
    e02_3(args.out / "E02.3 setup.svg")
    ga_selection(args.out / "GA selection.svg")
    print(f"diagrams: {args.out}")


if __name__ == "__main__":
    main()
