# CosmicStar

A causal learned world model of StarCraft II trained on ladder replays across multiple game builds (`5.0.14`–`5.0.17`), designed as the physics simulation foundation for an AlphaStar-scale agent.

Detailed package boundaries and module responsibilities are documented in [`src/cosmicstar/worldmodel/ARCHITECTURE.md`](src/cosmicstar/worldmodel/ARCHITECTURE.md).

## World Model Stack

| Component | Package | Step / Horizon | Role |
|---|---|---|---|
| **`L0` Physics** | `cosmicstar.worldmodel.l0_physics` | `k = 4` loops (`0.18 s`) / `224`-loop windows (`10 s`) | Causal entity, terrain, pointer, birth, discrete AoE effect, visibility/creep, and economy simulator |
| **Inspector** | `cosmicstar.worldmodel.inspector` | Real-time interactive GPU server | 2D battlefield canvas, fog-of-war/creep/`.s2ma` overlays, broadcast HUD, counterfactual sandbox, and `L0` embedding explorer |

## Repository Layout

| Path | Description |
|---|---|
| `src/cosmicstar/envs/` | Running the Windows SC2 client on Linux via Wine/Proton (`wine_run_config.py`), CDN build installer (`tact.py`), CASC storage reader (`casc.py`), and Battle.net depot (`depot.py`) |
| `src/cosmicstar/worldmodel/core/` | Canonical paths, SC2 engine constants, `Vocab`, unit/ability metadata catalogs, and runtime/checkpoint utilities |
| `src/cosmicstar/worldmodel/nn/` | Reusable neural primitives (`RoPE1D`, `RoPE2D`, `Heads`, `FlexSpatial`, `PairAttend`, `FeedForward`, `ResBlock`, `MapFourier`, `MapDecoder`) |
| `src/cosmicstar/worldmodel/data/` | `.cst` / Arrow state stores, replay action & deterministic selection trackers, command matching, `Game` window reader & collator, and epoch/split samplers |
| `src/cosmicstar/worldmodel/{l0_physics,inspector}/` | `L0` causal physics simulator and interactive GPU web inspector (`ui/`) |
| `scripts/` | Active training, evaluation, and inspection entrypoints (`train_physics.py`, `physics_baselines.py`, `inspect_worldmodel.py`) |
| `scripts/pipeline/` | One-time replay ingestion, engine state extraction, CASC GameData/balance export, ruleset graph building, and split generation utilities |
| `tests/` | Causal masking & gradient isolation (`test_physics_causality.py`), DAG architecture boundaries (`test_architecture_imports.py`), and checkpoint/Inspector smoke tests (`test_checkpoint_and_inspector_smoke.py`) |

`data/` (gitignored) stores replays, extracted Arrow/state views (`data/games_v3`), static ruleset catalogs, icons, and training runs.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e . --all-extras
.venv/bin/python scripts/pipeline/regen_s2proto.py
```

## Common Commands

```bash
# Train L0 causal tubelet physics simulator
PYTHONPATH=src .venv/bin/python scripts/train_physics.py --seqs 6 --frames 224 --accum 4 --steps 10000

# Launch the interactive L0 Physics & Replay Inspector web UI
PYTHONPATH=src .venv/bin/python scripts/inspect_worldmodel.py --port 8765

# Run architectural, causality, and checkpoint verification tests
PYTHONPATH=src .venv/bin/python tests/test_architecture_imports.py
PYTHONPATH=src .venv/bin/python tests/test_physics_causality.py
PYTHONPATH=src .venv/bin/python tests/test_checkpoint_and_inspector_smoke.py
```

## Running the SC2 Engine on Linux (Wine/Proton)

Blizzard's headless Linux builds stop at `4.10`; all `5.0.x` replays require the Windows client. `src/cosmicstar/envs/wine_run_config.py` registers a `pysc2` `RunConfig` (`WineLinux`) that launches `SC2_x64.exe` inside a Wine/GE-Proton prefix via `umu-run` (`$SC2PATH`), selecting the exact engine build per replay (`python -m cosmicstar.envs.tact <build>` installs older builds from Blizzard's CDN).
