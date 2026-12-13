"""Genetic algorithm with a VLM judge as tournament selection, after Miyazaki's main.py."""
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from thesis import genome, prompt, render, sim, vlm


@dataclass
class Settings:
    term: str = "adorably"
    prompt_version: str = "miyazaki"
    persona: str = "neutral"
    judge: str = "vlm"
    seed: int = 100
    ga_seed: int | None = None
    generations: int = 50
    population: int = 30
    mutation_rate: float = 0.01
    crossover_rate: float = 0.05
    max_attempts: int = 101
    focus: str = "shape"
    camera: render.Camera = field(default_factory=render.Camera)
    vlm_url: str = vlm.DEFAULT_URL
    vlm_seed: int = 42
    temperature: float = 0.0


@dataclass
class Robot:
    id: int
    genome: genome.Genome
    run: sim.Run


def run(settings, out_dir):
    out = Path(out_dir)
    rng = random.Random(settings.seed)
    state = load_state(out)
    if state is None:
        save_settings(settings, out)
        genomes = genome.random_population(settings.population, rng, settings.mutation_rate)
        rng = genome.breeding_rng(rng, settings.ga_seed)
        start, session = 0, 1
        save_state(out, start, genomes, rng, session)
    else:
        if json.loads((out / "settings.json").read_text())["settings"] != settings_dict(settings):
            raise ValueError(f"{out} holds a run with different settings")
        if json.loads((out / "settings.json").read_text())["prompt"] != build_prompt(settings):
            raise ValueError(f"{out} was run with a different prompt text; was a template or persona file edited?")
        genomes = [genome.Genome(g) for g in state["genotypes"]]
        rng.setstate(to_tuple(state["rng"]))
        start, session = state["next_generation"], state["session"] + 1
        print(f"resuming at generation {start} (session {session})")

    judge = make_judge(settings, out, session, rng)
    for generation in range(start, settings.generations):
        population = [Robot(i, g, sim.simulate(g.body, g.actuator_phases)) for i, g in enumerate(genomes)]
        save_generation(population, generation, out)
        if generation == settings.generations - 1:
            break
        genomes = breed(population, judge, rng, settings, generation, out, session)
        save_state(out, generation + 1, genomes, rng, session)
    (out / "state.json").write_text(json.dumps({"finished": True, "session": session}))
    print(f"done: {out}")


def breed(population, judge, rng, settings, generation, out, session):
    children = []
    tournament = 0
    while len(children) < len(population):
        parents = []
        for _ in range(2):
            parents.append(select_parent(population, judge, rng, settings, generation, tournament, out, session))
            tournament += 1
        first, second = parents[0].genome.copy(), parents[1].genome.copy()
        if rng.random() < settings.crossover_rate:
            first, second = genome.crossover(first, second, rng, settings.mutation_rate)
        children.append(genome.mutate(first, rng, settings.mutation_rate))
        children.append(genome.mutate(second, rng, settings.mutation_rate))
    return children


def select_parent(population, judge, rng, settings, generation, tournament, out, session):
    for attempt in range(settings.max_attempts):
        i, j = rng.sample(range(len(population)), 2)
        a, b = population[i], population[j]
        winner, calls = judge(a, b, generation=generation, tournament=tournament, attempt=attempt)
        log_attempt(out, generation, tournament, attempt, a, b, winner, calls, session)
        print(f"gen {generation:3d}  tournament {tournament:2d}  try {attempt:3d}:  {a.id:2d} vs {b.id:2d}  "
              f"{' / '.join(str(c['selection']) for c in calls) or 'random'}  ->  "
              f"{winner.id if winner else 'inconsistent'}", flush=True)
        if winner is not None:
            return winner
    fallback = (a, b)[rng.randint(0, 1)]
    log_attempt(out, generation, tournament, settings.max_attempts, a, b, fallback, [], session, gave_up=True)
    print(f"gen {generation:3d}  tournament {tournament:2d}: no consistent answer, chose {fallback.id} at random")
    return fallback


def make_judge(settings, out, session, rng):
    if settings.judge == "random":
        return RandomJudge(rng)  # the GA's generator, so state.json restores it too
    if settings.judge == "vlm":
        return VlmJudge(settings, out, session)
    raise ValueError(f"unknown judge {settings.judge!r}")


class RandomJudge:
    def __init__(self, rng):
        self.rng = rng

    def __call__(self, a, b, generation, tournament, attempt):
        return (a, b)[self.rng.randint(0, 1)], []


class VlmJudge:
    def __init__(self, settings, out, session):
        self.settings = settings
        self.prompt = build_prompt(settings)
        self.out = out
        self.session = session

    def __call__(self, a, b, generation, tournament, attempt):
        s = self.settings
        image_dir = self.out / "images" / f"gen_{generation:03d}"
        image_dir.mkdir(parents=True, exist_ok=True)
        calls = []
        for order, (top, bottom) in enumerate([(a, b), (b, a)]):
            image = image_dir / f"t{tournament:02d}_try{attempt:03d}_order{order}.png"
            render.pair(top.run, bottom.run, s.camera).save(image)
            meta = dict(generation=generation, tournament=tournament, attempt=attempt, order=order,
                        top=top.id, bottom=bottom.id, term=s.term, persona=s.persona,
                        prompt_version=s.prompt_version, session=self.session)
            calls.append(vlm.judge(image, self.prompt, self.out / "calls.jsonl", url=s.vlm_url,
                                   temperature=s.temperature, seed=s.vlm_seed, meta=meta))
        answers = (calls[0]["selection"], calls[1]["selection"])
        if answers == ("top", "bottom"):
            return a, calls
        if answers == ("bottom", "top"):
            return b, calls
        return None, calls


def build_prompt(settings):
    return prompt.build(settings.term, settings.persona, settings.camera, settings.focus, settings.prompt_version)


def settings_dict(settings):
    d = json.loads(json.dumps(asdict(settings)))
    if d["ga_seed"] is None:
        del d["ga_seed"]
    return d


def save_settings(settings, out):
    out.mkdir(parents=True, exist_ok=True)
    text = build_prompt(settings)
    (out / "prompt.txt").write_text(text)
    (out / "settings.json").write_text(json.dumps({"settings": settings_dict(settings), "prompt": text}, indent=2))


def save_generation(population, generation, out):
    rows = []
    for robot in population:
        body = robot.genome.body
        x = np.concatenate([[robot.run.x0], robot.run.x])
        rows.append({
            "id": robot.id,
            "genotype": robot.genome.genes,
            "voxels": {name: int((body == t).sum()) for t, name in
                       [(1, "rigid"), (2, "soft"), (3, "h_actuator"), (4, "v_actuator")]},
            "displacement_x": float(x[-1] - x[0]),
            "path_length_x": float(np.abs(np.diff(x)).sum()),
        })
    path = out / "generations" / f"gen_{generation:03d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))


def log_attempt(out, generation, tournament, attempt, a, b, winner, calls, session, gave_up=False):
    record = {
        "generation": generation, "tournament": tournament, "attempt": attempt,
        "a": a.id, "b": b.id,
        "answers": [c["selection"] for c in calls],
        "p_top": [c["p_top"] for c in calls],
        "winner": winner.id if winner else None,
        "gave_up": gave_up, "session": session,
    }
    with (out / "tournaments.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def save_state(out, next_generation, genomes, rng, session):
    state = {"next_generation": next_generation, "genotypes": [g.genes for g in genomes],
             "rng": rng.getstate(), "session": session}
    tmp = out / "state.json.tmp"
    tmp.write_text(json.dumps(state))
    tmp.replace(out / "state.json")


def load_state(out):
    path = out / "state.json"
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    if state.get("finished"):
        raise ValueError(f"{out} holds a finished run")
    return state


def to_tuple(x):
    return tuple(to_tuple(v) for v in x) if isinstance(x, list) else x
