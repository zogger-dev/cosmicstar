"""SC2 unit metadata catalogs and casualty/cancellation cost tables."""

from __future__ import annotations

import json
from typing import Any

from .paths import UNIT_DATA_PATH

# Temporary / 0-cost summoned / auxiliary units excluded from combat casualty tallies.
# Note: Carrier `Interceptor`s are intentionally NOT excluded — docking inside a Carrier
# hangar never emits `SUnitDiedEvent` or `cst.dead_id` (`death = -1`), whereas Interceptors
# shot down mid-air or destroyed inside a dying Carrier cost 15 minerals each in SC2 5.0.x
# (`unit_data.json` id 85) and count toward SC2's `m_scoreValueMineralsLostArmy`.
EXCLUDE_FROM_CASUALTIES: frozenset[str] = frozenset(
    {
        "larva",
        "egg",
        "adeptphaseshift",
        "kd8charge",
        "pointdefensedrone",
        "autoturret",
        "ravenrepairdrone",
        "broodling",
        "broodlingescort",
        "locustmp",
        "locustmpflying",
        "disruptorphased",
        "parasiticbombdummy",
        "mule",
        "creeptumor",
        "creeptumorburrowed",
        "creeptumorqueen",
        "changeling",
        "changelingzealot",
        "changelingmarine",
        "changelingmarineshield",
        "changelingzergling",
        "changelingzerglingwings",
    }
)

# Base Zerg structure build costs excluding the 50m morphing Drone (for 25% cancellation loss).
# Note: `NydusCanal` (`unit_data.json` id 142) is Blizzard's internal name for the Nydus Worm
# exit head — it is spawned by a `NydusNetwork` without consuming a Drone and costs (75, 75).
ZERG_BUILD_COSTS: dict[str, tuple[int, int]] = {
    "extractor": (25, 0),
    "extractorrich": (25, 0),
    "spawningpool": (200, 0),
    "hatchery": (275, 0),
    "evolutionchamber": (75, 0),
    "roachwarren": (150, 0),
    "banelingnest": (100, 50),
    "hydraliskden": (100, 100),
    "spire": (150, 150),
    "greaterspire": (150, 200),
    "ultraliskcavern": (150, 200),
    "infestationpit": (100, 100),
    "spinecrawler": (100, 0),
    "sporecrawler": (75, 0),
    "nydusnetwork": (150, 150),
    "nyduscanal": (75, 75),
    "lurkerdenmp": (100, 150),
}


def load_unit_metadata(unit_data_path: str = UNIT_DATA_PATH) -> dict[int, dict[str, Any]]:
    """Loads per-unit-id metadata (`name`, `race`, `minerals`, `vespene`, `category`, ...)."""
    out: dict[int, dict[str, Any]] = {}
    with open(unit_data_path) as f:
        raw_ud = json.load(f)
    for k, u in raw_ud.items():
        uid = int(k)
        cat = "other"
        if u.get("worker"):
            cat = "worker"
        elif u.get("structure"):
            cat = "structure"
        elif u.get("food", 0) > 0:
            cat = "army"
        out[uid] = {
            "name": u.get("name", f"Unit_{uid}"),
            "race": u.get("race", 0),
            "minerals": u.get("minerals", 0),
            "vespene": u.get("vespene", 0),
            "food": u.get("food", 0.0),
            "structure": bool(u.get("structure", False)),
            "worker": bool(u.get("worker", False)),
            "flying": bool(u.get("flying", False)),
            "radius": float(u.get("radius", 0.5) or 0.5),
            "category": cat,
        }
    return out
