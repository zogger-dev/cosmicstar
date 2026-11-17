# CosmicStar World Model Architecture

## 1. Strict Acyclic Package Graph

All code under `src/cosmicstar/worldmodel/` follows an acyclic dependency hierarchy enforced by [`tests/test_architecture_imports.py`](../../../tests/test_architecture_imports.py):

- **`core/`** *(zero internal dependencies)*:
  - `paths.py`: canonical dataset, asset, and checkpoint locations (`resolve_vocab_path`).
  - `constants.py`: SC2 engine capacities and player-common keys (`PC_KEYS`).
  - `vocab.py`: discrete concept vocabulary (`Vocab`).
  - `tables.py`: unit & ability metadata catalogs and casualty/cancellation cost tables (`load_unit_metadata`, `load_ability_name_maps`, `EXCLUDE_FROM_CASUALTIES`, `ZERG_BUILD_COSTS`).
  - `runtime.py`: deterministic Torch/Inductor/TF32 environment configuration, `_orig_mod` `state_dict` cleaning, atomic checkpoint saving, and host-RAM watchdog.
- **`nn/`** *(depends only on PyTorch)*:
  - `layers.py`: `mlp`, SwiGLU `FeedForward`, `CellNorm`, `ResBlock`, `MapFourier`, `MapDecoder`.
  - `rope.py`: 1D loop-time (`RoPE1D`) and 2D map-plane (`RoPE2D`, `cos_sin`, `rotate`) rotary embeddings.
  - `attention.py`: grouped-query `Heads`, pointer-biased `PairAttend`, and analytical-gradient `FlexSpatial` / `Attend`.
- **`data/`** *(depends on `core/` and `cosmicstar.envs`)*:
  - `statefile.py`, `arrow_state.py`, `corpus.py`, `gamedata.py`: replay metadata, CASC XML catalogs, and binary/Arrow state stores.
  - `replay_actions.py`, `selection_tracker.py`, `command_join.py`, `action_tokens.py`: lossless interface action parsing, burst folding, selection tracking, and executed-command matching.
  - `game_store.py`: multi-view `Game` window reader, neutral reconciliation, gas/transport containment, `effect_ages`, and `collate`.
  - `splits.py` & `epochs.py`: `EXCLUDED` filter, patch/map split helpers, thread-safe LRU `Games` pool, and bucketed epoch window planner.
- **`l0_physics/`** *(depends on `core/`, `nn/`, `data/`)*:
  - `encoders.py`: entity, action, effect, and global token encoders + `5x5` 1-cell terrain stencil.
  - `trunk.py`: `Tower`, causal spatiotemporal `Block`, `PhysicsEncoder` (`k = 4` tubelet compression at `d_tube = 256`), and `pointer_pairs`.
  - `heads.py`: `RowHead` (`f_src` logit/stay residuals), `BirthHead`, `EffPersistHead`, `EffSpawnHead`, and `RecipientHead`.
  - `losses.py` & `model.py`: `Physics` orchestrator + Hungarian birth/AoE matching, snapshot-masked `REG` Huber losses, map residual decoding, and detached diagnostic probes.
- **`inspector/`** *(composes `core/`, `data/`, `l0_physics/`)*:
  - `service.py`, `physics_frame.py`, `replay_hud.py`, `map_s2ma.py`, `icons.py`, plus zero-build static UI under `ui/` (`index.html`, `styles.css`, `js/*.js`).

## 2. Historical Design Notes

- [`README.md`](README.md): empirical replay extraction notes, Editor balance export quirks, and selection-tracker measurements.
- [`REPLAY_EVENTS.md`](REPLAY_EVENTS.md): annotated catalog of raw `s2protocol` game events.
- [`DESIGN_physics.md`](DESIGN_physics.md): design notes for `L0` causal physics (superseded early drafts live in [`docs/archive/`](../../../docs/archive/)).
