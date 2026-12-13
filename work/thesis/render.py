"""Draw VLM input images from EvoGym point positions: a red robot on visible ground."""
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps


@dataclass(frozen=True)
class Camera:
    frame_px: int = 165
    view: float = 12.0
    ground_row: float = 0.82
    track_x: bool = True
    ground: bool = True
    tick: float = 2.0
    robot_color: tuple = (255, 0, 0)
    background: tuple = (255, 255, 255)
    ground_color: tuple = (150, 150, 150)
    tick_color: tuple = (90, 90, 90)
    supersample: int = 4


def voxel_quads(body):
    body = np.asarray(body)
    h, w = body.shape
    filled = body != 0
    nb = {}
    for y in range(h):
        for x in range(w):
            if filled[y, x]:
                nb[x, y] = dict(T=y > 0 and filled[y-1, x], B=y < h-1 and filled[y+1, x],
                                L=x > 0 and filled[y, x-1], R=x < w-1 and filled[y, x+1])
    pts, n, out = {}, 0, []
    for y in range(h):
        for x in range(w):
            if not filled[y, x]:
                continue
            c = nb[x, y]
            top, bot = ((x, y-1) if c["T"] else None), ((x, y+1) if c["B"] else None)
            left, right = ((x-1, y) if c["L"] else None), ((x+1, y) if c["R"] else None)
            tl = (x-1, y-1) if (c["T"] and nb[top]["L"]) or (c["L"] and nb[left]["T"]) else None
            tr = (x+1, y-1) if (c["T"] and nb[top]["R"]) or (c["R"] and nb[right]["T"]) else None
            bl = (x-1, y+1) if (c["B"] and nb[bot]["L"]) or (c["L"] and nb[left]["B"]) else None
            br = (x+1, y+1) if (c["B"] and nb[bot]["R"]) or (c["R"] and nb[right]["B"]) else None
            me = pts.setdefault((x, y), {})
            for corner, cands in (("tl", [(top, "bl"), (left, "tr"), (tl, "br")]),
                                  ("tr", [(top, "br"), (right, "tl"), (tr, "bl")]),
                                  ("bl", [(bot, "tl"), (left, "br"), (bl, "tr")]),
                                  ("br", [(bot, "tr"), (right, "bl"), (br, "tl")])):
                idx = None
                for cell, cc in cands:  # later matches overwrite earlier ones, as in the C++
                    v = pts.get(cell, {}).get(cc) if cell else None
                    if v is not None:
                        idx = v
                if idx is None:
                    idx, n = n, n + 1
                me[corner] = idx
            out.append([me["tl"], me["tr"], me["br"], me["bl"]])
    return out


def frame(pos, quads, cx, camera=Camera(), ground_y=1.0):
    ss = camera.supersample
    size = camera.frame_px * ss
    s = size / camera.view
    gy = camera.ground_row * size
    to_px = lambda x, y: ((x - cx) * s + size / 2, gy - (y - ground_y) * s)
    im = Image.new("RGB", (size, size), camera.background)
    d = ImageDraw.Draw(im)
    if camera.ground:
        d.rectangle([0, gy, size, size], fill=camera.ground_color)
        if camera.tick:
            first = math.floor((cx - camera.view) / camera.tick) * camera.tick
            for xt in np.arange(first, cx + camera.view, camera.tick):
                px = to_px(xt, ground_y)[0]
                d.line([px, gy, px, size], fill=camera.tick_color, width=ss)
    for idx in quads:
        d.polygon([to_px(*pos[:, i]) for i in idx], fill=camera.robot_color)
    return im.resize((camera.frame_px, camera.frame_px), Image.LANCZOS)


def strip(run, camera=Camera()):
    frames = [frame(pos, run.quads, pos[0].mean() if camera.track_x else run.x0, camera) for pos in run.poses]
    gap = 4
    row = Image.new("RGB", (len(frames) * (camera.frame_px + gap) - gap, camera.frame_px), (0, 0, 0))
    for k, im in enumerate(frames):
        row.paste(im, (k * (camera.frame_px + gap), 0))
    return ImageOps.expand(row, border=4, fill="black")


FOCUS = {
    "shape": "- Focus only on how the object's shape changes over time.",
    "move": "- Consider both how the object's shape changes over time and how it moves along the ground.",
}


def image_description(camera=Camera(), focus="shape", n_frames=4):
    steps = ", ".join(["t"] + [f"t+{k}" for k in range(1, n_frames)])
    lines = [
        "## Image Description",
        "",
        f"In this image, there are two frame sequences (top and bottom rows), each containing {n_frames} chronological "
        f"frames (time steps: {steps}) of a red object from left to right:",
        "",
    ]
    if camera.ground:
        lines.append("- The red object is a soft body resting on grey ground, seen from the side.")
    level = "the ground line is at the same height in every frame and " if camera.ground else ""
    if camera.track_x:
        lines.append("- The camera follows the object horizontally, so it stays roughly centred left to right. "
                     f"The camera never moves up or down and never zooms: {level}the object is drawn at its true size, "
                     "so the objects in the two rows can differ in size.")
    else:
        lines.append(f"- The camera is fixed: it does not move or zoom between frames, so {level}objects are drawn at "
                     "their true size and the two rows can differ in size. An object that moves can drift away from "
                     "the centre and partly or completely leave the frame.")
    if camera.ground and camera.tick and camera.track_x:
        lines.append("- The dark vertical tick marks are fixed to the ground. If they shift between frames, the object "
                     "has moved along the ground.")
    lines += [
        "- The red object remains completely whole and intact at all times, never splitting or separating into multiple parts.",
        "- Each frame is enclosed by a black border.",
    ]
    if focus is not None:
        lines.append(FOCUS[focus])
    return "\n".join(lines) + "\n"


def with_description(prompt, camera=Camera(), focus="shape"):
    start, end = prompt.find("## Image Description"), prompt.find("## Step-by-Step Analysis Process")
    if start < 0 or end < start:
        raise ValueError("prompt does not contain Miyazaki's Image Description section")
    return prompt[:start] + image_description(camera, focus) + "\n" + prompt[end:]


def pair(top, bottom, camera=Camera()):
    rows = [strip(top, camera), strip(bottom, camera)]
    gap = 50
    out = Image.new("RGB", (rows[0].width, 2 * rows[0].height + gap), (255, 255, 255))
    out.paste(rows[0], (0, 0))
    out.paste(rows[1], (0, rows[0].height + gap))
    return out
