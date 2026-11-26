"""Default-on autocast per unit type, per ruleset, from the game data.

The engine does not report autocast, and replays record only toggles, so a unit that
was never toggled needs its type's default. The default lives in the game data: an
ability in the unit's AbilArray (UnitData) is on by default when the ability has both
Flags AutoCast and AutoCastOn (AbilData); an ArmMagazine (Carrier, Brood Lord hangars)
says it per InfoArray slot instead, with Flags AutoBuild and AutoBuildOn.

Layering: Core, Liberty, Swarm and Void from the build's dump
(data/worldmodel/gamedata/<build>, scripts/pipeline/extract_gamedata.py), then every
other mod in the ruleset's dependency list (rules/index.json), in order, read from the
Battle.net cache. The season balance mod (the dependency that ships UnitData) takes the
place of VoidMulti; built-in mods (Core..Void, TeamsNN) are stub files in the cache. A
ruleset is skipped when one of its mods is not in the cache or none of them is a season
mod.

Names to raw engine ids through the ruleset's rules dump: the CAbil id is `link_name`,
the command index is `link_index` (0 for the ability-level flags; slot N-1 for InfoArray
`AmmoN`), unit ids by name.

Output (--out): {ruleset: {unit raw id: [ability raw ids on by default]}}

    python scripts/pipeline/build_autocast_defaults.py
"""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import mpyq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
from cosmicstar.envs import depot, wine_run_config  # noqa: E402
from cosmicstar.worldmodel.core.paths import (  # noqa: E402
    AUTOCAST_DEFAULTS_PATH,
    GAMEDATA_DIR,
    RULES_DIR,
)

BUILTIN = ("core", "liberty", "swarm", "void")
STUB = b"Standard Data: "
CATALOGS = ("AbilData", "UnitData")

# 94137_715f8b55 (melee, 5.0.14): unit -> ability on by default, and capable but off
CHECK_RULESET = "94137_715f8b55"
CHECK_ON = {
    54: 386,  # Medivac MedivacHeal
    79: 1042,  # Carrier CarrierHangar
    114: 1799,  # BroodLord BroodLordHangar
    73: 1819,  # Zealot Charge
    692: 2350,  # Cyclone LockOn
    498: 2099,  # WidowMine WidowMineAttack
    500: 2099,  # WidowMineBurrowed WidowMineAttack
    1910: 4113,  # ShieldBattery ShieldBatteryRechargeEx5
    62: 1518,  # Gateway UpgradeToWarpGate
    732: 2536,  # OracleStasisTrap OracleStasisTrapActivate
    1913: 3751,  # RavenRepairDrone RavenRepairDroneHeal
}
CHECK_OFF = {
    45: 316,  # SCV Repair
    268: 78,  # MULE MULERepair
    115: 1376,  # BanelingBurrowed BurrowBanelingUp
    117: 1384,
    118: 1388,
    119: 1392,
    120: 1396,
    125: 1435,
    131: 1514,
    690: 2342,
}


def builtin_xml(build, mod, catalog):
    path = os.path.join(
        GAMEDATA_DIR,
        str(build),
        "mods",
        f"{mod}.sc2mod",
        "base.sc2data",
        "gamedata",
        f"{catalog.lower()}.xml",
    )
    return open(path, "rb").read()


def mod_layers(build, mods, cache_dirs):
    """{catalog: [xml bytes in load order]}, plus the season mod's hash; None and the
    reason when the ruleset can't be built."""
    layers = {c: [builtin_xml(build, m, c) for m in BUILTIN] for c in CATALOGS}
    season = None
    for h in mods:
        path = depot.find_cached(cache_dirs, h, "s2ma")
        if path is None:
            return None, f"mod {h[:8]} not in the cache"
        with open(path, "rb") as f:
            if f.read(len(STUB)) == STUB:
                continue
        archive = mpyq.MPQArchive(path)
        # paths are spelled base.sc2data or Base.SC2Data depending on the mod
        names = {n.decode().lower(): n for n in archive.files}
        for c in CATALOGS:
            name = names.get(f"base.sc2data\\gamedata\\{c.lower()}.xml")
            if name is not None:
                layers[c].append(archive.read_file(name))
        if "base.sc2data\\gamedata\\unitdata.xml" in names:
            season = h
    if season is None:
        return None, "no season mod among its dependencies"
    return layers, season


def entries(xmls):
    """{id: [parent, [elements in load order]]} over the layered files of one
    catalog."""
    out = {}
    for raw in xmls:
        for el in ET.fromstring(raw):
            cid = el.get("id")
            if el.tag is ET.Comment or cid is None:
                continue
            e = out.setdefault(cid, [None, []])
            e[0] = e[0] or el.get("parent")
            e[1].append(el)
    return out


def slot(index):
    """Command index of an InfoArray entry: 'Ammo1' / 'Train3' name slots from 1."""
    if index.isdigit():
        return int(index)
    return int(re.search(r"(\d+)$", index).group(1)) - 1


def ability_flags(abil):
    """{ability id: {cmd index: (autocast, autocast on)}} with parents resolved."""
    memo = {}

    def resolve(cid):
        if cid not in memo:
            parent, els = abil.get(cid, (None, []))
            flags = {k: dict(v) for k, v in resolve(parent).items()} if parent else {}
            for el in els:
                for f in el.findall("Flags"):
                    if f.get("index") in ("AutoCast", "AutoCastOn"):
                        flags.setdefault(0, {})[f.get("index")] = f.get("value") == "1"
                for info in el.findall("InfoArray"):
                    for f in info.findall("Flags"):
                        if f.get("index") in ("AutoBuild", "AutoBuildOn"):
                            key = (
                                "AutoCast"
                                if f.get("index") == "AutoBuild"
                                else "AutoCastOn"
                            )
                            cmd = slot(info.get("index"))
                            flags.setdefault(cmd, {})[key] = f.get("value") == "1"
            memo[cid] = flags
        return memo[cid]

    return {
        cid: {
            cmd: (f.get("AutoCast", False), f.get("AutoCastOn", False))
            for cmd, f in resolve(cid).items()
        }
        for cid in abil
    }


def abil_arrays(unit):
    """{unit id: [ability links]} with parents, indexed patches and removals applied."""
    memo = {}

    def resolve(cid):
        if cid not in memo:
            parent, els = unit.get(cid, (None, []))
            arr = list(resolve(parent)) if parent else []
            for el in els:
                for a in el.findall("AbilArray"):
                    idx = a.get("index")
                    if idx is None:
                        if a.get("removed") == "1":
                            raise ValueError(
                                f"{cid}: AbilArray removal without an index"
                            )
                        arr.append(a.get("Link"))
                        continue
                    k = int(idx)
                    arr.extend([None] * (k + 1 - len(arr)))
                    # a removed slot stays as a gap, so later indices keep their place
                    arr[k] = None if a.get("removed") == "1" else a.get("Link")
            memo[cid] = arr
        return memo[cid]

    return {cid: [a for a in resolve(cid) if a] for cid in unit}


def defaults(layers, rules):
    """({unit raw id: [ability raw ids on]}, number of capable-but-off pairs)."""
    flags = ability_flags(entries(layers["AbilData"]))
    arrays = abil_arrays(entries(layers["UnitData"]))
    raw = {
        (a["link_name"], a["link_index"]): a
        for a in rules["abilities"]
        if a.get("link_name")
    }
    unit_id = {u["name"]: u["unit_id"] for u in rules["units"] if u.get("name")}
    out, off = {}, 0
    for name, uid in unit_id.items():
        for link in arrays.get(name, []):
            for cmd, (capable, on) in flags.get(link, {}).items():
                if not capable:
                    continue
                if not on:
                    off += 1
                    continue
                a = raw.get((link, cmd))
                if a is None or not a.get("allow_autocast"):
                    raise ValueError(
                        f"{name}: {link} command {cmd} is not an autocast"
                        " ability in the rules dump"
                    )
                out.setdefault(uid, set()).add(a["ability_id"])
    return {u: sorted(a) for u, a in sorted(out.items())}, off


def self_check(table):
    got = table[CHECK_RULESET]
    for u, a in CHECK_ON.items():
        assert a in got.get(u, []), f"{CHECK_RULESET}: unit {u} lacks default-on {a}"
    for u, a in CHECK_OFF.items():
        assert a not in got.get(u, []), f"{CHECK_RULESET}: unit {u} has {a} on"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=RULES_DIR)
    ap.add_argument("--out", default=AUTOCAST_DEFAULTS_PATH)
    args = ap.parse_args()
    index = json.load(open(os.path.join(args.rules, "index.json")))
    cache_dirs = wine_run_config.battlenet_cache_dirs()
    table = {}
    for key, info in sorted(index.items()):
        layers, season = mod_layers(info["base_build"], info["mods"], cache_dirs)
        if layers is None:
            print(f"{key} ({info['game_version']}): skipped, {season}")
            continue
        rules = json.load(open(os.path.join(args.rules, key + ".json")))
        on, off = defaults(layers, rules)
        table[key] = {str(u): a for u, a in on.items()}
        print(
            f"{key} ({info['game_version']}, season {season[:8]}): {len(on)} unit"
            f" types, {sum(map(len, on.values()))} default-on pairs, {off} capable"
            " but off"
        )
    self_check({k: {int(u): a for u, a in v.items()} for k, v in table.items()})
    with open(args.out, "w") as f:
        json.dump(table, f, indent=1)
    print(
        f"wrote {len(table)} rulesets to {args.out}; {CHECK_RULESET} matches the check"
    )


if __name__ == "__main__":
    main()
