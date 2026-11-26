"""Raw engine ids per ruleset: autocast defaults, replay (link, command) pairs, and the
check that several rulesets can share one id space.

The reference tables (E_unit, E_abil, E_buff, E_upgrade) are indexed by raw engine
id, one table per kind. That is only sound when every ruleset in a run gives each id the
same meaning; `check_id_space` fails the run otherwise. Ids that exist in only some
rulesets (Stim and Hallucination at 4134-4137, added by some map mods) are fine.

Replays name an ability by its catalog link number and command index; the Editor
exports (data/worldmodel/ability_links.json, scripts/pipeline/build_link_table.py) turn
that into the raw id. Autocast defaults come from
scripts/pipeline/build_autocast_defaults.py.
"""

import json
import os

from ..core.paths import ABILITY_LINKS_PATH, AUTOCAST_DEFAULTS_PATH, RULES_DIR

# kind -> (rules list, id field, the fields that give an id its meaning)
KINDS = {
    "ability": ("abilities", "ability_id", ("link_name", "link_index")),
    "unit": ("units", "unit_id", ("name",)),
    "buff": ("buffs", "buff_id", ("name",)),
    "upgrade": ("upgrades", "upgrade_id", ("name",)),
}
MAX_CONFLICTS = 10  # reported in the error


class RulesetIds:
    """Per-ruleset id lookups over the rules dumps, link tables and autocast
    defaults."""

    def __init__(
        self,
        rules_dir=RULES_DIR,
        links_path=ABILITY_LINKS_PATH,
        autocast_path=AUTOCAST_DEFAULTS_PATH,
    ):
        self.rules_dir = rules_dir
        self.links = json.load(open(links_path))
        self.autocast = json.load(open(autocast_path))
        self.index = json.load(open(os.path.join(rules_dir, "index.json")))
        self._rules = {}
        self._abilities = {}

    def rules(self, key):
        if key not in self._rules:
            self._rules[key] = json.load(
                open(os.path.join(self.rules_dir, f"{key}.json"))
            )
        return self._rules[key]

    def abilities(self, key):
        """{raw ability id: its rules row}."""
        if key not in self._abilities:
            self._abilities[key] = {
                a["ability_id"]: a for a in self.rules(key)["abilities"]
            }
        return self._abilities[key]

    def defaults(self, key):
        """{unit raw id: tuple of ability raw ids on by default}."""
        if key not in self.autocast:
            raise KeyError(
                f"no autocast defaults for ruleset {key}"
                " (scripts/pipeline/build_autocast_defaults.py)"
            )
        return {int(u): tuple(a) for u, a in self.autocast[key].items()}

    def raw_ability(self, key, link, cmd):
        """Raw ability id of a replay's (link number, command index). A link missing
        from the ruleset's own table (incomplete Editor exports) is taken from another
        table of the same build: link numbers are fixed per build."""
        build = self.index[key]["base_build"]
        cmd_key = f"{link}:{cmd}"
        own = self.links.get(key, {}).get("commands", {})
        entry = own.get(cmd_key) or next(
            (
                t["commands"][cmd_key]
                for t in self.links.values()
                if t["base_build"] == build and cmd_key in t["commands"]
            ),
            None,
        )
        if entry is None:
            raise KeyError(f"{key}: no ability for link {link} command {cmd}")
        a = self.abilities(key).get(entry["api"], {})
        named = (a.get("link_name"), a.get("link_index"))
        if named != (entry["name"], entry["index"]):
            raise KeyError(
                f"{key}: link {link} command {cmd} is {entry['name']}/{entry['index']},"
                f" but raw id {entry['api']} is {named[0]}/{named[1]}"
            )
        return entry["api"]

    def check_id_space(self, keys):
        """Raises if two of the rulesets give one id different meanings."""
        keys = sorted(keys)
        conflicts = []
        for kind, (table, id_field, fields) in KINDS.items():
            meaning = {}  # id -> (first ruleset that has it, its meaning there)
            for key in keys:
                for row in self.rules(key)[table]:
                    m = tuple(row.get(f) for f in fields)
                    first = meaning.setdefault(row[id_field], (key, m))
                    if first[1] != m:
                        conflicts.append(
                            f"{kind} {row[id_field]}: {first[0]} {first[1]}, {key} {m}"
                        )
        if conflicts:
            raise ValueError(
                f"{len(conflicts)} ids differ between rulesets:\n  "
                + "\n  ".join(conflicts[:MAX_CONFLICTS])
            )

    def sizes(self, keys):
        """{kind: rows a table indexed by raw id needs} (largest id + 1) over the
        rulesets."""
        return {
            kind: 1
            + max(row[id_field] for key in keys for row in self.rules(key)[table])
            for kind, (table, id_field, _) in KINDS.items()
        }
