# Persona-conditioned VLM selection of evolving soft robots

Code for *Persona-Conditioned Vision-Language Models as Selectors for Evolving Soft Robots* (K. Thas, R. Suzuki, K. Glette; AROB 2027). A genetic algorithm evolves EvoGym soft-voxel robots, and a vision-language model conditioned on a persona picks the winner of each pairwise tournament.

Project page: [arob2027.kathas.no](https://arob2027.kathas.no). Code and run data: [doi:10.5281/zenodo.25158454](https://doi.org/10.5281/zenodo.25158454)

## Layout

- `work/thesis/`: GA loop (`ga.py`), genetic operators (`genome.py`), simulation (`sim.py`), renderer (`render.py`), prompt building (`prompt.py`) and the VLM client (`vlm.py`).
- `work/scripts/`: entry points for evolution, cross-evaluation and analysis (usage at the top of each file).
- `work/prompts/`: prompt template `v1.md` and the persona texts in `personas/`.
- `miyazaki/code/`: the baseline code by Miyazaki et al. (MIT), included unchanged; see `miyazaki/README.md`.

## Setup

Python 3.10 only (evogym 2.0.0 ships a 3.10 wheel). With [mise](https://mise.jdx.dev) and [uv](https://docs.astral.sh/uv/):

```bash
cd work && mise exec -- uv sync
```

The judge is Gemma 4 12B (Q4_K_M GGUF with its vision projector) served by llama.cpp build b11574 at temperature 0. `scripts/serve_vlm.sh gemma-4-12b` starts it on `127.0.0.1:8080`, expecting the weights in `~/models/<hf repo>/`. Requests disable prompt caching and thinking, which otherwise make temperature-0 answers vary.

## Running

```bash
cd work
mise exec -- uv run python scripts/evolve.py --prompt v1 --term adorably --persona child-3 --seed 100 --generations 20
mise exec -- uv run python scripts/evolve.py --judge random --seed 100 --generations 20   # no VLM needed
mise exec -- uv run python scripts/e02_cross_eval.py --help                               # cross-evaluation
mise exec -- uv run python scripts/e02_analyze.py --prefix E02.2_adorably                 # population analysis
```

Runs write to `work/out/` and resume when the same command is rerun. A seed reproduces Miyazaki's generation 0 for that seed. Physics is bit-identical on Linux x86; on Apple silicon displacements differ slightly. Temperature-0 answers are deterministic per GPU type but can differ between GPU types, so run all conditions of one comparison on one machine.

Paper figures: `scripts/arob_fig_cross.py` draws Figs. 4-6 from the Zenodo `analysis/` folder unpacked into `work/out/analysis/`. `scripts/arob_fig_robots.py draw` draws Fig. 3 from `paper/arob/fig-robots-poses.json` (`simulate` re-creates the poses from the runs, Linux only). Both write to `work/paper/arob/figures/`.

## Licence

MIT (`LICENSE`). Miyazaki et al.'s code keeps its own MIT licence.
