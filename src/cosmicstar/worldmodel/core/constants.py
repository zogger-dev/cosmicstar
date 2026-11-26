"""Shared StarCraft II engine schema constants."""

from __future__ import annotations

# Engine player / tag / mod constants
NEUTRAL_PLAYER = 16  # engine owner id of neutral units
ENGINE_TAG_OFFSET = 1 << 32
SC2_MODS = ("core", "liberty", "swarm", "void", "voidmulti")

# Player-common vector columns (from pysc2 Observation.player_common)
PC_KEYS = (
    "minerals",
    "vespene",
    "food_cap",
    "food_used",
    "food_army",
    "food_workers",
    "idle_worker_count",
    "army_count",
    "warp_gate_count",
    "larva_count",
)
PC = {name: i for i, name in enumerate(PC_KEYS)}

# Engine unit / effect / buff / control-group schema capacities
GAS_TYPES = (
    20,
    61,
    88,
    1943,
    1955,
    1956,
    1960,
    1980,
    1981,
)  # refinery, assimilator, extractor (+ rich variants across builds)
WORKER_TYPES = (45, 84, 104)  # SCV, probe, drone
GAS_GAP_LOOPS = 64  # longest out-of-sight gas harvest gap bridged (~2.9 s)

N_BUFF_IDS = 512
N_RAW_ABILITY_IDS = 4160  # raw ability ids reach 4137 (5.0.14/5.0.15); a multiple of 64
N_RAW_UNIT_IDS = 2048  # raw unit type ids reach 2004 (5.0.14/5.0.15), 2009 (5.0.17)
N_UPGRADE_IDS = 320  # raw upgrade ids reach 305
N_EFFECT_IDS = 64
EFF_WAVES = 6  # wavelengths from 4 to 1024 game loops for effect age Fourier features
C_GROUPS = 11  # control groups 0..9 + active selection (10)
