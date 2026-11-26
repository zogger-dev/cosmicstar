"""`WorldModelInspector` service composing `L0` `Physics` and the SC2 broadcast replay HUD."""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import threading
from typing import Any

import torch

from ..core import Vocab, paths, runtime
from ..core.tables import (
    EXCLUDE_FROM_CASUALTIES,
    ZERG_BUILD_COSTS,
    load_unit_metadata,
)
from ..data import (
    EXCLUDED,
    ActionVocab,
    Game,
    base_paths,
    game_store,
    of_patch,
    statefile,
)
from ..l0_physics import Physics, infer_physics_arch
from ..nn.rope import ROPE_SHORTEST
from .map_s2ma import S2MAMapCache, clean_player_name
from .physics_frame import PhysicsFrameMixin
from .replay_hud import ReplayHudMixin

logger = logging.getLogger(__name__)

# Production abilities by the game data's own naming, as the extractor splits them
# (scripts/pipeline/extract_states.py PRODUCTION): only for the production cards
PRODUCTION_LINK = re.compile(r"Train|Research|AddOns|UpgradeTo|MorphTo|MorphBuilding", re.I)


class WorldModelInspector(
    PhysicsFrameMixin,
    ReplayHudMixin,
):
    """Stateful GPU inspector engine for `L0` `Physics` and SC2 replay HUD."""

    def __init__(
        self,
        games_dir: str = paths.GAMES_DIR,
        vocab_path: str = paths.VOCAB_PATH,
        split_path: str = paths.SPLITS_PATH,
        unit_data_path: str = paths.UNIT_DATA_PATH,
        ckpt: str = paths.DEFAULT_L0_CKPT,
        patch: str = "",
        device: str = "cuda",
    ):
        self.lock = threading.Lock()
        self.device = device
        self.games_dir = games_dir
        self.patch = patch

        self.vocab = Vocab.load(vocab_path)
        self.avocab = ActionVocab()
        self.s2ma_cache = S2MAMapCache()

        self.unit_meta: dict[int, dict[str, Any]] = load_unit_metadata(unit_data_path)
        self._unit_costs: dict[str, tuple[int, int]] = {
            u["name"].lower(): (int(u.get("minerals", 0)), int(u.get("vespene", 0)))
            for u in self.unit_meta.values()
            if "name" in u
        }
        self._replay_path_map: dict[str, str] = {
            os.path.basename(rp)[: -len(".SC2Replay")]: rp
            for rp in glob.glob(os.path.join(paths.REPLAYS_DIR, "**", "*.SC2Replay"), recursive=True)
        }
        self.exclude_from_dead: frozenset[str] = EXCLUDE_FROM_CASUALTIES
        self._structure_names: frozenset[str] = frozenset(
            u["name"].lower()
            for u in self.unit_meta.values()
            if u.get("structure") and "name" in u
        )
        self.zerg_build_costs: dict[str, tuple[int, int]] = dict(ZERG_BUILD_COSTS)

        self._ruleset_names: dict[str, dict[str, Any]] = {}

        with open(split_path) as f:
            split = json.load(f)
        unseen_ids = set(split["held_out_games"]) - set(EXCLUDED)
        map_val_ids = set(split.get("held_out_map_games", [])) - set(EXCLUDED)
        all_found = {
            k: v for k, v in base_paths(games_dir, None).items() if k not in set(EXCLUDED)
        }
        if patch:
            all_found = of_patch(all_found, patch)
        self.unseen_bases = {k: all_found[k] for k in unseen_ids if k in all_found}
        self.map_val_bases = {k: all_found[k] for k in map_val_ids if k in all_found}
        self.train_bases = {
            k: v
            for k, v in all_found.items()
            if k not in self.unseen_bases and k not in self.map_val_bases
        }
        self.all_bases = {**self.unseen_bases, **self.map_val_bases, **self.train_bases}
        self.game_subset = {
            **{gid: "unseen_games" for gid in self.unseen_bases},
            **{gid: "held_out_map_games" for gid in self.map_val_bases},
            **{gid: "train" for gid in self.train_bases},
        }

        self.catalog: list[dict[str, Any]] = []
        self.catalog_by_id: dict[str, dict[str, Any]] = {}
        self._build_catalog()

        self._open_games: dict[str, Game] = {}
        self._last_frame_cache: dict[str, Any] = {}
        self._cst_cache: dict[str, Any] = {}

        self._model_arch: dict[str, Any] = {}
        self.active_ckpt = ""
        if ckpt and os.path.exists(ckpt):
            self.load_checkpoint(ckpt)
        else:
            self._model_arch = dict(
                d=128,
                blocks=6,
                heads=8,
                kv_heads=4,
                dh=128,
                ff=1024,
                spatial_every=1,
                tubelet=4,
                d_tube=256,
                rope_lo=ROPE_SHORTEST,
            )
            self.model = Physics(
                self.vocab,
                self.avocab,
                moving_neutrals=game_store.MOVING_NEUTRALS,
                **self._model_arch,
            ).to(device).eval()

    def _build_catalog(self) -> None:
        race_short = {"Terran": "T", "Zerg": "Z", "Protoss": "P", "Random": "R"}
        items = []
        for gid, base in self.all_bases.items():
            try:
                cst = statefile.load(f"{base}.p1.cst")
                meta = json.loads(str(cst["meta"]))
                players = meta.get("players", [])
                p1 = players[0] if len(players) > 0 else {}
                p2 = players[1] if len(players) > 1 else {}
                r1 = race_short.get(p1.get("race", ""), "?")
                r2 = race_short.get(p2.get("race", ""), "?")
                n1 = clean_player_name(p1.get("name", "Player 1")) or "Player 1"
                n2 = clean_player_name(p2.get("name", "Player 2")) or "Player 2"
                dur = int(meta.get("duration_loops", 0))
                map_name = meta.get("map_name", os.path.basename(os.path.dirname(base)))
                res1 = p1.get("result", "")
                res2 = p2.get("result", "")
                winner = 1 if res1 == "Win" else (2 if res2 == "Win" else 0)
                item = {
                    "gid": gid,
                    "subset": self.game_subset.get(gid, "train"),
                    "map": map_name,
                    "map_name": map_name,
                    "matchup": f"{r1}v{r2}",
                    "p1_name": n1,
                    "p2_name": n2,
                    "p1_race": p1.get("race", "Terran"),
                    "p2_race": p2.get("race", "Zerg"),
                    "p1_mmr": p1.get("mmr", 0),
                    "p2_mmr": p2.get("mmr", 0),
                    "p1_result": res1,
                    "p2_result": res2,
                    "winner": winner,
                    "duration_loops": dur,
                    "duration_s": round(dur / 22.4, 1),
                    "duration_sec": round(dur / 22.4, 1),
                }
                items.append(item)
                self.catalog_by_id[gid] = item
            except Exception:
                continue
        order = {"unseen_games": 0, "held_out_map_games": 1, "train": 2}
        items.sort(
            key=lambda d: (
                order.get(d["subset"], 9),
                -max(d.get("p1_mmr", 0) or 0, d.get("p2_mmr", 0) or 0),
                d["gid"],
            )
        )
        self.catalog = items

    def list_checkpoints(self) -> dict[str, list[str]]:
        ckpts = sorted(
            glob.glob("data/worldmodel/runs/physics*/model_*.pt"),
            key=os.path.getmtime,
            reverse=True,
        )
        seen = []
        for p in ([self.active_ckpt] if self.active_ckpt else []) + ckpts:
            if p and os.path.exists(p) and p not in seen:
                seen.append(p)
        return {"l0": seen[:25]}

    def ruleset_names(self, ruleset: str) -> dict[str, Any]:
        """Names from a game's own ruleset: 'abilities' {raw id: 'link/button'} (a
        research's button is the upgrade's name), 'production' {raw ids of production
        abilities} and 'upgrades' {raw id: name}."""
        if ruleset not in self._ruleset_names:
            rules = game_store.rule_ids().rules(ruleset)
            # a research ability by the upgrade it gives, as the tracker names it
            gives = {
                u["ability_id"]: u["name"] for u in rules["upgrades"] if "ability_id" in u
            }
            abil = {}
            for a in rules["abilities"]:
                button = gives.get(a["ability_id"], a.get("button_name"))
                parts = [a.get("link_name"), button]
                abil[a["ability_id"]] = "/".join(p for p in parts if p) or a.get(
                    "friendly_name", f"Abil_{a['ability_id']}"
                )
            abil[0] = "None"  # raw id 0 (Null): no order
            self._ruleset_names[ruleset] = dict(
                abilities=abil,
                production={
                    a["ability_id"]
                    for a in rules["abilities"]
                    if PRODUCTION_LINK.search(a.get("link_name") or "")
                },
                upgrades={u["upgrade_id"]: u["name"] for u in rules["upgrades"]},
            )
        return self._ruleset_names[ruleset]

    def load_checkpoint(self, path: str) -> None:
        """Loads a checkpoint, refusing one whose unit encoder doesn't match this code
        (missing or reshaped enc.entities.* tensors) instead of running it with a
        random encoder. Other mismatched tensors are left as initialized."""
        with self.lock:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            raw_m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            if isinstance(raw_m, dict):
                sd = runtime.clean_state_dict(raw_m)
                arch = infer_physics_arch(path, ck, sd)
                model = (
                    Physics(
                        self.vocab,
                        self.avocab,
                        moving_neutrals=game_store.MOVING_NEUTRALS,
                        **arch,
                    ).to(self.device)
                    if arch != self._model_arch
                    else self.model
                )
                m_sd = model.state_dict()
                bad = [
                    k
                    for k, v in m_sd.items()
                    if k.startswith("enc.entities.")
                    and (k not in sd or sd[k].shape != v.shape)
                ]
                if bad:
                    raise ValueError(
                        f"{path}: {len(bad)} encoder tensors missing or reshaped (e.g."
                        f" {', '.join(bad[:4])}): a checkpoint from before the entity"
                        " encoder redesign (2026-11-26), which this code cannot run"
                    )
                ck_m = {
                    k: v
                    for k, v in sd.items()
                    if k in m_sd and m_sd[k].shape == v.shape
                }
                model.load_state_dict(ck_m, strict=False)
                self.model, self._model_arch = model, arch
            self.model.eval()
            self.active_ckpt = path
            self._last_frame_cache.clear()

    def _get_game(self, gid: str) -> Game:
        if gid not in self._open_games:
            if len(self._open_games) >= 6:
                oldest = next(iter(self._open_games))
                del self._open_games[oldest]
            base = self.all_bases[gid]
            g = Game(base, self.vocab)
            g._load_actions(self.avocab)
            self._open_games[gid] = g
        return self._open_games[gid]
