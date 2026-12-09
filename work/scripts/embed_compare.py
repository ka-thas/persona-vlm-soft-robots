"""Compare image embeddings as a phenotype space for one generation of GA runs (out/evolve/<run>/).

Miyazaki embedded each robot's four-frame strip with CLIP and drew a UMAP of the vectors. This script embeds the same
robots with several models and measures which embedding puts robots that are known to be alike next to each other.

    mise exec -- uv run --group embed python scripts/embed_compare.py --prefix E02.1_beautifully
    mise exec -- uv run --group embed python scripts/embed_compare.py --prefix E02.1_beautifully --models clip-frames

Needs the strips robots/gen_XXX/idNN.png of the generation (scripts/render_generation.py, on a Linux host).

Embeddings (--models, default all four):
    clip-strip   CLIP on the whole strip, letterboxed to a square so no frame is cropped (closest to Miyazaki)
    clip-frames  CLIP on each of the four frames, the four unit vectors concatenated
    dinov3       DINOv3 (self-supervised, no text) on each frame, concatenated
    egemma2      EmbeddingGemma 2 with the four frames as four images of one input
Always included for reference, no model needed:
    genotype     Hamming distance over the 49 voxel-type genes
    pixels       the robot's silhouette in the four frames at 32x32

Robots with the same genotype in the same run are counted once: they have identical images, so they would be each
other's nearest neighbours in every embedding. All measures use each robot's K nearest neighbours (cosine distance):

    Lineage      share of neighbours that descend from the same generation-0 robot (nearest founder, same seed)
    Condition    share of the nearest neighbours from other runs that have the same condition
    Body R2      how well the neighbours' mean predicts the voxel counts (mean R2 over the four types and the total)
    Motion R2    the same for |displacement_x| and path_length_x
    Hamming rho  Spearman correlation between embedding distance and voxel Hamming distance over all pairs
    Trust        trustworthiness of the 2D UMAP: 1 if no robot gets map neighbours that are far away in the embedding

Lineage and Condition are printed with their chance level (the value for neighbours picked at random).

Writes to out/analysis/embed/<name>/: emb_<embedding>.npz (cached vectors of all robots; delete to recompute),
metrics.csv, coords_<embedding>.csv (UMAP x, y per robot), maps.png (one UMAP per embedding, coloured by
condition, marker by seed) and maps.html (the same maps as one self-contained page: hovering a legend entry
highlights its robots in every map, hovering a robot shows its strip, clicking a robot highlights its lineage).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "scripts"))
from e02_analyze import EVOLVE, ORDER, VOXEL_TYPES, bodies, color, founders, table  # noqa: E402

K = 10
MODEL_IDS = {
    "clip": "openai/clip-vit-base-patch32",
    "dinov3": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "egemma2": "google/embeddinggemma-2",
}
MODELS = ["clip-strip", "clip-frames", "dinov3", "egemma2"]
BORDER = GAP = 4  # thesis/render.py strip()
MARKERS = "osD^vP*X"


# ── Robots ──────────────────────────────────────────────────────────────────

def load(path, generation):
    """One dict per robot of the generation (default: the last saved one)."""
    s = json.loads((path / "settings.json").read_text())["settings"]
    saved = sorted(path.glob("generations/gen_*.json"))
    gen = int(saved[-1].stem.split("_")[1]) if generation is None else generation
    rows = json.loads((path / "generations" / f"gen_{gen:03d}.json").read_text())
    near = founders(bodies(json.loads(saved[0].read_text())), bodies(rows))
    robots = []
    for row, founder in zip(rows, near):
        strip = path / "robots" / f"gen_{gen:03d}" / f"id{row['id']:02d}.png"
        if not strip.exists():
            sys.exit(f"{strip} is missing. Run scripts/render_generation.py {path} --generation {gen} on a Linux host.")
        robots.append({
            "key": f"{path.name}/{gen}/{row['id']}", "run": path.name, "seed": s["seed"], "strip": strip,
            "condition": "random" if s["judge"] == "random" else s["persona"],
            "frame_px": s["camera"]["frame_px"], "body": row["genotype"][0::2],
            "lineage": (s["seed"], int(founder)),
            "traits": [*(row["voxels"][t] for t in VOXEL_TYPES), sum(row["voxels"].values()),
                       abs(row["displacement_x"]), row["path_length_x"]],
        })
    return robots


def frames(robot):
    """The strip cut back into its frames."""
    im, px = Image.open(robot["strip"]).convert("RGB"), robot["frame_px"]
    n = (im.width - 2 * BORDER + GAP) // (px + GAP)
    return [im.crop((BORDER + k * (px + GAP), BORDER, BORDER + k * (px + GAP) + px, BORDER + px)) for k in range(n)]


def letterbox(robot):
    im = Image.open(robot["strip"]).convert("RGB")
    square = Image.new("RGB", (im.width, im.width), (255, 255, 255))
    square.paste(im, (0, (im.width - im.height) // 2))
    return square


# ── Embeddings ──────────────────────────────────────────────────────────────

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def per_frame(robots, embed_images):
    """Embed every frame, then join each robot's unit vectors into one."""
    stack = [frames(r) for r in robots]
    n = len(stack[0])
    flat = unit(embed_images([im for fs in stack for im in fs]))
    return flat.reshape(len(robots), n * flat.shape[1])


def image_encoder(name):
    """A function images -> vectors for a transformers vision model (CLIP image tower or DINOv3 CLS token)."""
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_IDS[name])
    model = AutoModel.from_pretrained(MODEL_IDS[name]).to(device).eval()

    def embed(images, batch=64):
        out = []
        for i in range(0, len(images), batch):
            inputs = processor(images=images[i:i + batch], return_tensors="pt").to(device)
            with torch.no_grad():
                if name == "clip":
                    v = model.get_image_features(**inputs)
                    v = v if torch.is_tensor(v) else v.pooler_output  # newer transformers return an output object
                else:
                    v = model(**inputs).pooler_output
            out.append(v.float().cpu().numpy())
        return np.concatenate(out)

    return embed


def embed_egemma2(robots):
    """One vector per robot: its frames as separate images of a single input, in order."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_IDS["egemma2"], config_kwargs={"audio_config": None})
    inputs = []
    for r in robots:
        fs = frames(r)
        inputs.append({"text": "<|image|>" * len(fs), "image": fs})
    return np.asarray(model.encode(inputs, batch_size=8, show_progress_bar=True), dtype=np.float32)


def embed_pixels(robots, size=32):
    out = []
    for r in robots:
        masks = []
        for im in frames(r):
            a = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32)
            masks.append((a[..., 0] - a[..., 1]).ravel() / 255)  # red robot on white and grey: R minus G
        out.append(np.concatenate(masks))
    return np.array(out, dtype=np.float32)


def embed(name, robots):
    if name == "pixels":
        return embed_pixels(robots)
    if name == "egemma2":
        return embed_egemma2(robots)
    if name == "clip-strip":
        return image_encoder("clip")([letterbox(r) for r in robots])
    return per_frame(robots, image_encoder(name.split("-")[0]))


def cached(name, robots, out):
    """Vectors for all robots, from emb_<name>.npz if it holds exactly these robots."""
    path, keys = out / f"emb_{name}.npz", np.array([r["key"] for r in robots])
    if path.exists():
        saved = np.load(path)
        if np.array_equal(saved["keys"], keys):
            return saved["vectors"]
    vectors = embed(name, robots)
    np.savez_compressed(path, keys=keys, vectors=vectors)
    return vectors


# ── Measures ────────────────────────────────────────────────────────────────

def cosine_distance(x):
    x = unit(x.astype(np.float64))
    return np.clip(1 - x @ x.T, 0, None)


def hamming(robots):
    b = np.array([r["body"] for r in robots])
    return (b[:, None, :] != b[None, :, :]).sum(-1).astype(float)


def share(order, same, k):
    """(mean share of the first k allowed neighbours that are `same`, the share expected by chance). `order` holds
    each robot's neighbours by distance, with -1 padding after the allowed ones."""
    got, chance = [], []
    for i, row in enumerate(order):
        row = row[row >= 0]
        if len(row):
            got.append(same[i, row[:k]].mean())
            chance.append(same[i, row].mean())
    return float(np.mean(got)), float(np.mean(chance))


def measures(d, robots, ham, k):
    n = len(robots)
    order = np.argsort(d + np.diag(np.full(n, np.inf)), axis=1, kind="stable")[:, :-1]  # self sorts last
    run = np.array([r["run"] for r in robots])
    lineage = np.array([f"{r['lineage']}" for r in robots])
    condition = np.array([r["condition"] for r in robots])

    lin, lin_chance = share(order, lineage[:, None] == lineage[None, :], k)
    other = np.where(run[order] != run[:, None], order, -1)
    other = np.array([np.concatenate([row[row >= 0], np.full((row < 0).sum(), -1)]) for row in other])
    con, con_chance = share(other, condition[:, None] == condition[None, :], k)

    traits = np.array([r["traits"] for r in robots], dtype=float)
    predicted = traits[order[:, :k]].mean(1)
    r2 = 1 - ((traits - predicted) ** 2).sum(0) / ((traits - traits.mean(0)) ** 2).sum(0)

    upper = np.triu_indices(n, 1)
    return {"lineage": lin, "lineage_chance": lin_chance, "condition": con, "condition_chance": con_chance,
            "body_r2": float(r2[:5].mean()), "motion_r2": float(r2[5:].mean()),
            "hamming_rho": float(spearmanr(d[upper], ham[upper]).statistic)}


def umap_2d(d, seed):
    import umap
    import warnings
    from sklearn.manifold import trustworthiness

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # precomputed distances and a fixed seed both warn
        xy = umap.UMAP(metric="precomputed", n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(d)
    return xy, float(trustworthiness(d, xy, n_neighbors=K, metric="precomputed"))


def plot(coords, robots, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    seeds = sorted({r["seed"] for r in robots})
    conditions = sorted({r["condition"] for r in robots}, key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))
    cols = min(3, len(coords))
    rows = -(-len(coords) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.ravel()[len(coords):]:
        ax.axis("off")
    for ax, (name, xy) in zip(axes.ravel(), coords.items()):
        for s, seed in enumerate(seeds):
            pick = [i for i, r in enumerate(robots) if r["seed"] == seed]
            ax.scatter(xy[pick, 0], xy[pick, 1], c=[color(robots[i]["condition"]) for i in pick],
                       marker=MARKERS[s % len(MARKERS)], s=22, alpha=0.8, linewidths=0)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    # two legend rows (conditions, then seeds) so neither is cut off at the figure's edge
    handles = [Line2D([], [], marker="o", ls="", color=color(c), label=c) for c in conditions]
    seed_handles = [Line2D([], [], marker=MARKERS[s % len(MARKERS)], ls="", color="#52514e", label=f"seed {seed}")
                    for s, seed in enumerate(seeds)]
    bottom = 0.09 / rows
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, bottom / 2), ncol=len(handles),
               frameon=False)
    fig.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=len(seed_handles),
               frameon=False)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path, dpi=150)


def html_map(coords, robots, rows, path):
    """The UMAPs as one self-contained interactive page (template HTML_MAP below), strips inlined as small PNGs."""
    import base64
    import io
    import random

    def thumb(r):
        im = Image.open(r["strip"]).convert("RGB")
        im = im.resize((round(im.width * 88 / im.height), 88), Image.LANCZOS).quantize(16)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    conditions = sorted({r["condition"] for r in robots}, key=lambda c: ORDER.index(c) if c in ORDER else len(ORDER))
    seeds = sorted({r["seed"] for r in robots})
    order = list(range(len(robots)))
    random.Random(0).shuffle(order)  # draw order mixed, so no condition sits on top everywhere
    data = {
        "title": f"{path.parent.name} phenotype embeddings",
        "chance": {"lineage": rows[0]["lineage_chance"], "condition": rows[0]["condition_chance"]},
        "conds": [{"name": c, "color": color(c), "n": sum(r["condition"] == c for r in robots)} for c in conditions],
        "seeds": [{"seed": s, "marker": MARKERS[k % len(MARKERS)]} for k, s in enumerate(seeds)],
        "robots": [{"run": r["run"], "gen": int(r["key"].split("/")[1]), "id": int(r["key"].split("/")[2]),
                    "cond": r["condition"], "seed": r["seed"], "founder": int(r["lineage"][1]),
                    "vox": [int(v) for v in r["traits"][:5]], "disp": round(float(r["traits"][5]), 2),
                    "img": thumb(r)} for r in robots],
        "emb": [{"name": row["embedding"], "lineage": row["lineage"], "condition": row["condition"],
                 "xy": [[round(float(x), 3), round(float(y), 3)] for x, y in coords[row["embedding"]]]}
                for row in rows],
        "order": order,
    }
    page = HTML_MAP.replace("__TITLE__", data["title"]).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    path.write_text(page)


HTML_MAP = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fcfcfb;--panel:#fff;--ink:#1f1e1c;--ink2:#5f5e5a;--muted:#8a8985;--rule:#e4e3de;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1400px;margin:0 auto;padding:0 16px}
header{padding-top:16px}
h1{font-size:18px;font-weight:600;margin:0 0 2px}
.sub{color:var(--ink2);margin:0;font-size:13px}
.legend{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--rule);padding:8px 0;
  display:flex;flex-wrap:wrap;gap:2px 4px;align-items:center}
.legend button{font:inherit;font-size:13px;display:inline-flex;align-items:center;gap:6px;padding:3px 9px;
  border:1px solid transparent;border-radius:999px;background:none;color:var(--ink);cursor:pointer}
.legend button:hover{border-color:var(--rule)}
.legend button.on{border-color:var(--ink2);background:var(--panel)}
.legend .n{color:var(--muted);font-size:12px}
.legend .sep{width:1px;height:18px;background:var(--rule);margin:0 6px}
.legend .clear{color:var(--ink2)}
.status{font-size:12px;color:var(--ink2);min-height:18px;margin:6px 0 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(380px,100%),1fr));gap:12px;padding:10px 0 24px}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:8px;padding:8px 10px 6px}
.panel h2{font-size:14px;font-weight:600;margin:0}
.panel .m{font-size:12px;color:var(--ink2);margin:0 0 2px}
svg{width:100%;height:auto;display:block;cursor:crosshair}
.tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--rule);border-radius:8px;
  box-shadow:0 4px 18px rgba(0,0,0,.14);padding:8px;font-size:12px;display:none;z-index:5;width:340px;color:var(--ink)}
.tip img{display:block;width:100%;border-radius:4px;margin-bottom:6px;border:1px solid var(--rule)}
.tip .h{display:flex;align-items:center;gap:6px;font-weight:600;font-size:13px}
.tip .dim{color:var(--ink2)}
.dot{width:10px;height:10px;border-radius:50%;flex:none}
</style></head>
<body>
<div class="wrap">
<header><h1 id="title"></h1><p class="sub" id="sub"></p></header>
<div class="legend" id="legend"></div>
<p class="status" id="status"></p>
<div class="grid" id="grid"></div>
</div>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const S = 400, PAD = 12, R = 3.2, NS = "http://www.w3.org/2000/svg";
const color = Object.fromEntries(D.conds.map(c => [c.name, c.color]));
const marker = Object.fromEntries(D.seeds.map(s => [s.seed, s.marker]));
const $ = id => document.getElementById(id);

function shape(m, x, y, r) {
  const f = v => v.toFixed(2);
  switch (m) {
    case "s": return `M${f(x-r*.85)},${f(y-r*.85)}h${f(1.7*r)}v${f(1.7*r)}h${f(-1.7*r)}z`;
    case "D": return `M${f(x)},${f(y-r*1.2)}L${f(x+r*1.2)},${f(y)}L${f(x)},${f(y+r*1.2)}L${f(x-r*1.2)},${f(y)}z`;
    case "^": return `M${f(x)},${f(y-r*1.2)}L${f(x+r*1.05)},${f(y+r*.8)}L${f(x-r*1.05)},${f(y+r*.8)}z`;
    case "v": return `M${f(x)},${f(y+r*1.2)}L${f(x+r*1.05)},${f(y-r*.8)}L${f(x-r*1.05)},${f(y-r*.8)}z`;
    default: return `M${f(x-r)},${f(y)}a${f(r)},${f(r)} 0 1,0 ${f(2*r)},0a${f(r)},${f(r)} 0 1,0 ${f(-2*r)},0`;
  }
}
function el(tag, attrs) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; }

// state: legend hover wins over pinned entries; a clicked robot pins its lineage (same seed and founder)
const st = { hoverCond: null, hoverSeed: null, conds: new Set(), seeds: new Set(), lineage: null, robot: null };

$("title").textContent = D.title;
$("sub").textContent = `${D.robots.length} robots (distinct bodies per run). Chance: lineage ${D.chance.lineage.toFixed(2)}, ` +
  `persona ${D.chance.condition.toFixed(2)}. Hover a legend entry to highlight, click to keep it; hover a robot for its strip, ` +
  `click it for its lineage; Esc clears.`;

// legend
const legend = $("legend"), buttons = [];
function icon(svgShape, fill) {
  const s = el("svg", { viewBox: "0 0 12 12", width: 12, height: 12 });
  s.style.width = "12px"; s.style.cursor = "inherit";
  s.appendChild(el("path", { d: shape(svgShape, 6, 6, 4.2), fill }));
  return s;
}
function addButton(kind, value, label, n, ic) {
  const b = document.createElement("button");
  b.appendChild(ic);
  b.append(label);
  if (n != null) { const c = document.createElement("span"); c.className = "n"; c.textContent = n; b.appendChild(c); }
  b.onmouseenter = () => { st[kind === "cond" ? "hoverCond" : "hoverSeed"] = value; update(); };
  b.onmouseleave = () => { st[kind === "cond" ? "hoverCond" : "hoverSeed"] = null; update(); };
  b.onclick = () => { const set = kind === "cond" ? st.conds : st.seeds; set.has(value) ? set.delete(value) : set.add(value); update(); };
  b.dataset.kind = kind; b.dataset.value = value;
  legend.appendChild(b); buttons.push(b);
}
D.conds.forEach(c => addButton("cond", c.name, c.name, c.n, icon("o", c.color)));
const sep = document.createElement("span"); sep.className = "sep"; legend.appendChild(sep);
D.seeds.forEach(s => addButton("seed", String(s.seed), `seed ${s.seed}`, null, icon(s.marker, "#5f5e5a")));
const clear = document.createElement("button"); clear.className = "clear"; clear.textContent = "Clear";
clear.onclick = () => { st.conds.clear(); st.seeds.clear(); st.lineage = null; update(); };
legend.appendChild(clear);

// panels
const panels = D.emb.map(e => {
  const xs = e.xy.map(p => p[0]), ys = e.xy.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const k = (S - 2 * PAD) / Math.max(x1 - x0, y1 - y0);
  const ox = (S - k * (x1 - x0)) / 2, oy = (S - k * (y1 - y0)) / 2;
  const pts = e.xy.map(([x, y]) => [ox + k * (x - x0), S - (oy + k * (y - y0))]);
  const div = document.createElement("div"); div.className = "panel";
  div.innerHTML = `<h2>${e.name}</h2><p class="m">lineage ${e.lineage.toFixed(2)} · persona ${e.condition.toFixed(2)}</p>`;
  const svg = el("svg", { viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": `UMAP of the ${e.name} embedding` });
  const g = el("g", {});
  const marks = new Array(pts.length);
  for (const i of D.order) {
    const r = D.robots[i];
    const p = el("path", { d: shape(marker[r.seed], pts[i][0], pts[i][1], R), fill: color[r.cond], "fill-opacity": 0.85 });
    marks[i] = p; g.appendChild(p);
  }
  const top = el("g", {});  // highlighted marks are cloned here, above the faded ones
  const ring = el("circle", { r: 7, fill: "none", stroke: "#1f1e1c", "stroke-width": 1.6, visibility: "hidden" });
  svg.append(g, top, ring);
  div.appendChild(svg);
  $("grid").appendChild(div);
  const panel = { svg, pts, marks, top, ring };
  svg.addEventListener("pointermove", ev => hover(panel, ev));
  svg.addEventListener("pointerleave", () => { st.robot = null; rings(); tip.style.display = "none"; });
  svg.addEventListener("click", ev => {
    const i = nearest(panel, ev);
    if (i == null) st.lineage = null;
    else { const r = D.robots[i]; st.lineage = (st.lineage && st.lineage.seed === r.seed && st.lineage.founder === r.founder) ? null : { seed: r.seed, founder: r.founder }; }
    update();
  });
  return panel;
});

function active(r) {
  const cond = st.hoverCond ? r.cond === st.hoverCond : (!st.conds.size || st.conds.has(r.cond));
  const seed = st.hoverSeed ? String(r.seed) === st.hoverSeed : (!st.seeds.size || st.seeds.has(String(r.seed)));
  const lin = !st.lineage || (r.seed === st.lineage.seed && r.founder === st.lineage.founder);
  return cond && seed && lin;
}
function filtering() { return st.hoverCond || st.hoverSeed || st.conds.size || st.seeds.size || st.lineage; }

function nearest(panel, ev) {
  const m = panel.svg.getScreenCTM().inverse();
  const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m);
  const lim = 12 * S / panel.svg.clientWidth, f = filtering();
  let best = null, bd = lim * lim;
  panel.pts.forEach(([x, y], i) => {
    if (f && !active(D.robots[i])) return;
    const d = (x - p.x) ** 2 + (y - p.y) ** 2;
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}

const tip = $("tip");
function hover(panel, ev) {
  const i = nearest(panel, ev);
  if (i !== st.robot) { st.robot = i; rings(); }
  if (i == null) { tip.style.display = "none"; return; }
  const r = D.robots[i];
  tip.innerHTML = `<img src="${r.img}" alt="strip of robot ${r.id}">` +
    `<div class="h"><span class="dot" style="background:${color[r.cond]}"></span>${r.cond} · seed ${r.seed} · robot ${r.id}</div>` +
    `<div class="dim">${r.run}, generation ${r.gen}</div>` +
    `<div>founder: generation-0 robot ${r.founder}</div>` +
    `<div>voxels ${r.vox[4]} (rigid ${r.vox[0]}, soft ${r.vox[1]}, h ${r.vox[2]}, v ${r.vox[3]}) · |dx| ${r.disp}</div>` +
    `<div class="dim">click: highlight its lineage</div>`;
  tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 16, y = ev.clientY + 16;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 16;
  if (y + h > innerHeight - 8) y = Math.max(8, ev.clientY - h - 16);
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = y + "px";
}

// the hovered robot is ringed in every map
function rings() {
  for (const p of panels) {
    if (st.robot == null) { p.ring.setAttribute("visibility", "hidden"); continue; }
    const [x, y] = p.pts[st.robot];
    p.ring.setAttribute("cx", x); p.ring.setAttribute("cy", y); p.ring.setAttribute("visibility", "visible");
  }
}
function update() {
  const f = filtering();
  for (const p of panels) {
    p.top.replaceChildren();
    D.robots.forEach((r, i) => {
      const on = !f || active(r);
      p.marks[i].setAttribute("fill", on ? color[r.cond] : "#dddcd7");  // faded: light grey, stacks stay light
      p.marks[i].setAttribute("fill-opacity", on ? 0.85 : 0.35);
    });
    if (f) for (const i of D.order) if (active(D.robots[i])) p.top.appendChild(p.marks[i].cloneNode());
  }
  rings();
  for (const b of buttons) b.classList.toggle("on", (b.dataset.kind === "cond" ? st.conds : st.seeds).has(b.dataset.value));
  const n = D.robots.filter(active).length, parts = [];
  if (st.conds.size) parts.push([...st.conds].join(", "));
  if (st.seeds.size) parts.push([...st.seeds].map(s => "seed " + s).join(", "));
  if (st.lineage) parts.push(`lineage of generation-0 robot ${st.lineage.founder}, seed ${st.lineage.seed}`);
  $("status").textContent = f ? `${n} of ${D.robots.length} robots highlighted` + (parts.length ? ` · kept: ${parts.join(" · ")}` : "") : "";
}
addEventListener("keydown", e => { if (e.key === "Escape") { st.conds.clear(); st.seeds.clear(); st.lineage = null; update(); } });
update();
</script>
</body></html>
"""


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories")
    ap.add_argument("--prefix", help="use every out/evolve/<prefix>_*")
    ap.add_argument("--generation", type=int, help="default: each run's last saved generation")
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    ap.add_argument("--k", type=int, default=K, help="neighbours per robot")
    ap.add_argument("--umap-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="default out/analysis/embed/<prefix>[_gN]")
    args = ap.parse_args()
    paths = list(args.runs) + (sorted(EVOLVE.glob(f"{args.prefix}_*")) if args.prefix else [])
    paths = [p for p in paths if (p / "settings.json").exists()]
    if not paths:
        ap.error("no runs found")
    name = (args.prefix or "runs") + ("" if args.generation is None else f"_g{args.generation}")
    out = args.out or WORK / "out" / "analysis" / "embed" / name
    out.mkdir(parents=True, exist_ok=True)

    robots = [r for p in paths for r in load(p, args.generation)]
    seen, keep = set(), []
    for i, r in enumerate(robots):
        if (r["run"], tuple(r["body"])) not in seen:  # same voxel types: phases of non-actuators are inert, and
            seen.add((r["run"], tuple(r["body"])))    # a mutated actuator phase alone is kept out as near-identical
            keep.append(i)
    unique = [robots[i] for i in keep]
    print(f"{len(paths)} runs, {len(robots)} robots, {len(unique)} with distinct bodies within their run\n")

    ham = hamming(unique)
    distances = {"genotype": ham}
    for m in ["pixels", *args.models]:
        try:
            distances[m] = cosine_distance(cached(m, robots, out)[keep])
        except Exception as e:  # a gated or missing model must not stop the others
            print(f"{m}: skipped ({type(e).__name__}: {str(e).splitlines()[0][:200]})\n")

    rows, coords = [], {}
    for m, d in distances.items():
        row = {"embedding": m, **measures(d, unique, ham, args.k)}
        coords[m], row["trust"] = umap_2d(d, args.umap_seed)
        rows.append(row)
        with open(out / f"coords_{m}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "generation", "id", "condition", "seed", "x", "y"])
            for r, (x, y) in zip(unique, coords[m]):
                w.writerow([*r["key"].split("/"), r["condition"], r["seed"], f"{x:.4f}", f"{y:.4f}"])

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"k = {args.k}. Chance: lineage {rows[0]['lineage_chance']:.2f}, condition {rows[0]['condition_chance']:.2f}. "
          "genotype is the reference for Lineage, Body R2 and Hamming rho, which are defined from it.\n")
    table(["Embedding", "Lineage", "Condition", "Body R2", "Motion R2", "Hamming rho", "Trust"],
          [[r["embedding"], *(f"{r[c]:.2f}" for c in ("lineage", "condition", "body_r2", "motion_r2", "hamming_rho",
                                                       "trust"))] for r in rows])
    plot(coords, unique, out / "maps.png")
    html_map(coords, unique, rows, out / "maps.html")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
