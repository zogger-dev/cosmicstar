"""Dataset split helpers, patch/map filters, window selectors, and LRU `Games` pool."""

from __future__ import annotations

import collections
import json
import os
import threading

import numpy as np

from . import game_store, statefile

TOKENS_PER_WINDOW = 259  # beyond rows: 3 globals + 256 map grid cells
EXCLUDED: tuple[str, ...] = (
    "982fc2368b80adb3",
    "1ff02cd0dd2751fa",
    "c50626c6c77288c6",
    "5bf221dbd7045ab1",
    "d2de5d4aef655894",
)


def map_of(base: str) -> str:
    """Return a game's map directory hash from its base path."""
    return os.path.basename(os.path.dirname(base))


def _meta(base: str) -> dict:
    return json.loads(str(statefile.load(f"{base}.p1.cst")["meta"]))


def patch_of(base: str) -> str | None:
    """Return a game's SC2 version string (e.g. `'5.0.14'`) from its `.p1.cst` metadata."""
    return _meta(base).get("game_version")


def of_patch(bases: dict[str, str], patch: str) -> dict[str, str]:
    """Filter `bases` to games recorded on `patch` (empty `patch` keeps all builds)."""
    return {g: b for g, b in bases.items() if not patch or patch_of(b) == patch}


class Games:
    """Thread-safe LRU pool of open `game_store.Game` instances. The games' rulesets
    must share one raw id space (the reference tables are indexed by raw id): checked
    here, so a mixed set fails before it trains."""

    def __init__(
        self,
        bases: dict[str, str],
        vocab,
        avocab,
        keep: int = 48,
        map_ids: dict[str, int] | None = None,
        compact: bool = True,
    ):
        self.bases = bases
        self.vocab = vocab
        self.avocab = avocab
        self.keep = keep
        self.map_ids = map_ids or {}
        self.compact = compact
        self.open: collections.OrderedDict[str, game_store.Game] = (
            collections.OrderedDict()
        )
        self.lock = threading.Lock()
        game_store.rule_ids().check_id_space(
            {_meta(b)["ruleset"] for b in bases.values()}
        )

    def get(self, gid: str) -> game_store.Game:
        with self.lock:
            g = self.open.get(gid)
            if g is not None:
                self.open.move_to_end(gid)
                return g
        g = game_store.Game(self.bases[gid], self.vocab)
        g._load_actions(self.avocab)
        g.map_id = self.map_ids.get(map_of(self.bases[gid]), 0)
        with self.lock:
            self.open[gid] = g
            while len(self.open) > self.keep:
                self.open.popitem(last=False)
        return g

    def read(self, gid: str, t0: int, L: int, swap: bool):
        g = self.get(gid)
        t0 = min(t0, g.F - L - 1) if t0 >= 0 else np.random.randint(0, max(1, g.F - L))
        return g.window(t0, L, swap=swap, compact=self.compact)


def largest_windows(bases: dict[str, str], L: int, n: int):
    """Return `(game, frame)` of the `n` windows around the frames with the most tokens:
    live rows plus both views' order and rally tokens."""
    best = []
    for gid, base in bases.items():
        ix = np.load(base + ".index.npz")
        F_ = int(ix["F"])
        d = np.zeros(F_ + 2, np.int64)
        for s in game_store.SOURCES:
            np.add.at(d, ix[f"first{s}"], 1)
            np.add.at(d, ix[f"last{s}"] + 1, -1)
        c = np.cumsum(d)[:F_]
        for s in game_store.VIEWS:
            c += ix[f"nord{s}"] + ix[f"nrally{s}"].astype(np.int64)
        t = int(np.argmax(c))
        best.append((int(c[t]), gid, max(0, min(t - L // 2, F_ - L - 1))))
    best.sort(reverse=True)
    return [(g, t) for _, g, t in best[:n]], best[:n]


def fixed_windows(bases: dict[str, str], n: int, L: int, seed: int = 0):
    """Deterministic list of `n` `(gid, t0, swap)` evaluation windows."""
    rng = np.random.default_rng(seed)
    ids = [sorted(bases)[i] for i in rng.permutation(len(bases))]
    out = []
    for i in range(n):
        gid = ids[i % len(ids)]
        F_ = int(np.load(bases[gid] + ".index.npz")["F"])
        out.append((gid, int(rng.integers(0, max(1, F_ - L - 1))), bool(i % 2)))
    return out
