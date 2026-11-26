# Entity encoder redesign: design draft (2026-11-25)

Status: built (2026-11-26, bb7166c … a4cd5c0), untrained; see "What was built". Replaces `UnitEncoder` and the order part of the L0 trunk's
inputs (`l0_physics/encoders.py`, `trunk.py`). Sizes, the remaining unit inputs and
the other token types are still open (see the end).

## Why

The current `UnitEncoder` sums everything about a unit into one vector:

- **Three ID systems for one concept.** Orders and production use `vocab.ability`, available
  abilities use the raw engine id in a 4096-row table, and autocast and actions use
  (family, button). The model has to learn that they are the same thing.
- **The 4096 table is too small.** Every ruleset has ability ids up to 4133–4137, so 38–42 ids per
  ruleset are clipped onto row 4095 (`PortCity_Bridge_UnitE10Out`). MorphToBaneling,
  ShieldBatteryRecharge, EnergyRecharge, Salvage and the Observer/Overseer siege morphs all share
  that row in the embedding, the ability head and the ability-change hash.
- **Identity by name and engine number**, not by data, which doesn't carry across patches.
- **Type constants mixed with state** (max HP, radius, detection range, upgrade levels).
- **Plain sums lose which number belongs to which item** (a queued order's progress, for
  example).
- **Production is a copy of orders.** `prod_*` is `u.orders` filtered by a name regex
  (`Train|Research|AddOns|UpgradeTo|MorphTo|MorphBuilding`), so production is seen twice in the
  input and predicted twice by the queue head (`QUEUE + PROD` slots).
- **Queued order targets have no link.** Only the current order has a pointer edge, so a run-by
  that Shift-queues attacks on specific workers is invisible as such.

## Principles

- **Minimal processing.** Give the model the engine's data and the ruleset's data as tokens and
  let attention learn the relationships. Don't reproduce engine logic by hand: no resolving
  right-clicks, no applying upgrades to the data, no hand-made ability categories.
- **Game data makes the embeddings, replays teach their use.** Unit, ability, buff and upgrade
  embeddings are learned tables for now; a later model generates them from the ruleset's game
  data, so they carry across patches and mods. Everything downstream only ever looks rows up.
- **IDs are per ruleset.** Within a ruleset every reference to an ability uses the same id, so
  references are consistent. Nothing maps ids across patches; abilities that didn't change
  should land near each other once the generator produces the embeddings.
- **Cheap on the GPU.** No small transformers per unit. Prefer dense matrix multiplies, and
  gathers and scatters sized by the real item counts, over padding.

## Token types in the trunk

All of these share the spatial attention of a frame, alongside the map cells:

| Token | One per | New? |
|---|---|---|
| Unit | unit row | redesigned |
| Order | order in any unit's queue | new |
| Rally | rally point of a structure, egg or cocoon | new |
| Upgrade | upgrade a player has started, in the player set | new |
| Effect, player, global | as today | unchanged for now |

## Reference tables

`E_unit`, `E_abil`, `E_buff` and `E_upgrade` share one size, smaller than the model width (size
open). Keyed by (ruleset, raw engine id). With one ruleset that is a plain table; with several,
one table per ruleset or one table with an offset per ruleset. A ruleset is base build + data
version + the replay's mod dependencies (`corpus.ruleset_key`), so it is narrower than a patch.

Every ability reference uses `E_abil`: available abilities, autocast, orders and actions. The
raw engine id is the key. Actions and autocast toggles, which replays record as (ability link,
command index), are converted through that ruleset's own table (`rules/<ruleset>.json` maps
each raw id to `link_name` and `link_index`). Use the specific engine ids, not the general
ones, so an ability never gets two rows.

## Unit token

Two stages, so the ability pooling can be conditioned on the unit:

```
autocast_u = Σ_{a on autocast} W_ac · E_abil[a]
h_u        = MLP(concat(Linear(state_u), E_unit[type_u], autocast_u))
avail_u    = gated_pool(W_av · E_abil[a] for a available; query from h_u)
buffs_u    = gated_pool(E_buff[b] for b on the unit; query from h_u)
token_u    = MLP(concat(h_u, avail_u, log1p(n_avail), buffs_u, log1p(n_buffs), ...))
```

Orders are no longer part of the unit token (see order tokens).

### State vector

Only what changes during a game. Anything fixed by the type comes from `E_unit`, and upgrades
change it through attention to the upgrade tokens.

Keep:

- current HP and shields, as absolute amounts (log or scaled)
- energy, build progress (as left to go), facing, weapon cooldown
- cargo used, `contents` (resources left in a patch or geyser)
- the buff timer `buff_remain` / `buff_max`: the engine reports one timer per unit, for one buff
  it picks; the model works out which
- flags (see below), position as sine and cosine features
- control groups: 11 bits, multi-hot (groups 0–9 and the active selection), as today
- owner: 2 bits, one per player position: `[0,0]` neutral, `[1,0]` player 0, `[0,1]` player 1.
  Positions are shuffled per sample (`game_store` `swap`), so neither slot carries a bias
- perspective: the same 2 bits for whose information the frame holds: `[1,0]` or `[0,1]` a
  player's view, `[1,1]` the observer (`[0,0]` does not occur). With both in the state vector,
  the first-stage MLP can work out mine / enemy / neutral itself, with no attention needed

Drop:

- `hp_max`, `shield_max`, `radius`, `detect_range`, `radar_range`, `cargo_max`: fixed by the type,
  changed only by upgrades
- `atk_up`, `arm_up`, `shd_up`: the engine's per-unit upgrade levels (`attack_upgrade_level` and
  so on), covered by the upgrade tokens. These are unit fields, not buffs: no buff in the
  ruleset's 304 is a weapon, armor or shield level.
- `harvesters`, `ideal_harvesters`: derivable from workers and patches

Flags: keep HALLUC, POWERED, ACTIVE, BLIP and ONSCREEN, plus the `cloak` and `display` one-hots.
Drop the duplicates: FLYING and BURROWED (the type: `BarracksFlying`, `ZerglingBurrowed`),
CLOAKED and SNAPSHOT (the `cloak` and `display` one-hots), SELECTED (control-group bit 10, the
active selection). Today the encoder unpacks 16 bits of which 10 are used.

The one-hots are the engine's own enums, passed through as reported:

- `display_type`: 1 visible, 2 snapshot (a structure remembered in fog), 3 hidden,
  4 placeholder (a queued building not yet started).
- `cloak`: 0 unknown, 1 cloaked (enemy, not detected), 2 cloaked and detected, 3 not cloaked,
  4 cloaked, allied (own or ally).

Fix: today's encoder one-hots `display` in 1–3 and `cloak` in 0–3 (`encoders.py:101`), so a
placeholder and an own cloaked unit (Observer, Banshee, Dark Templar, burrowed units) get an
all-zero one-hot. CLOAKED covered value 4, so dropping it needs the full ranges: display 1–4,
cloak 0–4.

`cargo_slot`: keep, in the state vector. It is not cargo size (that is a type property, so it
comes from `E_unit`); it is a passenger's position in its transport (Medivac, Warp Prism,
Overlord, Bunker, Nydus). Players pick which unit to drop (Immortal juggling with a Prism), and
transports unload in the order units went in (a Nydus lets the first ones in out first), so the
position carries meaning. Fix: today it is numbered in row order (`game_store.py:1318`), which is
not load order. The engine's passenger list order is already stored (`pass_id`) and the loader
drops it; use that index instead. Workers inside a gas building (`inside = 2`, inferred) should get no
slot (today they are numbered too). The engine list is in load order and unloads take its front (see "Passenger order" under checks).

### Autocast

Autocast is a property of the unit: which of its abilities it has set to autocast. It is a
plain sum of `W_ac · E_abil[a]` (0–2 items, every one matters, no gate), in the first stage so
it shapes the availability query. `W_ac` and `W_av` are separate projections of the same
ability embedding, so "Heal on autocast" and "Heal castable now" are different vectors with one
identity behind them. Rejected: a separate `HealAutocast` row (two unrelated rows per ability
for the generator to keep consistent), and one shared "autocast" vector (doesn't say which
ability).

Data fix needed: the loader remembers replay toggles (`SetAutocast` commands applied to the
tracked selection) but has no state for a unit that was never toggled
(`game_store._autocast`: "its default isn't known"), so nearly every Medivac reads as Heal off.
Start each unit from the ruleset's game data instead: the abilities in its type's `AbilArray`
(`unitdata.xml`) whose ability has `Flags AutoCast` and `AutoCastOn` (`abildata.xml`), then
apply toggles. To verify: units produced after a toggle start at the default.

### Available abilities: gated pooling

The engine reports, per own unit and frame, the abilities castable now (cooldowns, energy,
tech, mode). This is the only spell-cooldown signal. Every available ability goes in, generic
commands included; the gate learns to weight down the uninformative ones.

```
q_u = W_q · LayerNorm(h_u)                    # H heads, d_k each
K   = W_k · E_abil[batch abilities]           # computed once per batch
V   = W_av · E_abil[batch abilities]
G   = sigmoid(q·Kᵀ / sqrt(d_k) + b) * M       # M: availability mask
P_u = concat over heads of (G @ V)
```

- **Sigmoid, not softmax.** Each ability is weighted on its own merits, an absent one adds
  exactly nothing, the count stays in the sum, and empty sets give 0 instead of NaN.
- **Dense masked matrix multiplies** over the abilities present in the batch, renumbered
  `0..A_b` and rounded up to a multiple of 64 or 128 so `torch.compile` doesn't recompile.
  About 99% of the entries are masked, but at 224 frames x ~300 rows x a few hundred columns
  it is ~10 GFLOP forward and ~40 MB per intermediate, negligible next to the trunk.
- **Gate starts open:** bias `b` ≈ +3, so it begins as a plain masked sum.
- **A few heads** (around 4, `d_k` 32). A learned "none" embedding marks an empty set; the log
  count goes in separately and keeps the scale in check (workers have up to 22).

Buffs use the same mechanism with `E_buff`.

## Order tokens

One token per order in a unit's queue, in the same spatial attention as the units. This
replaces the order pool in the unit token and the separate production list.

```
order token = W_ord · E_abil[ability] + E_slot[min(i, 8)] + MLP(1 − progress, targets-a-unit)
              + W_own · owner bits + order token-type embedding
```

- **`E_slot` has 9 rows:** slots 0–7 each get their own, and one is shared by every order at
  position 8 or later. Queues are usually 0–2 long; producers reach 5–7 (a Reactor runs two at
  once); Shift-queued moves reached 32 in a 150-file sample.
- **Position for RoPE2D:** the target point; for a unit target, the target's current position;
  with no target (Stop, Train, Research), the issuing unit's position. No target offset in the
  features.
- **Which orders are active:** slot 0, for every unit. Most orders (Move, Attack, Gather) have no
  progress at all, and a unit executes only its first order. The one exception is a producer
  with a Reactor, which runs its first two items at once; the second shows up as an item past
  slot 0 with nonzero progress. List positions are not stable items: when an item finishes,
  the rest move up.
- **Production is an ordinary order.** Whether an order produces something is learned from
  `E_abil`, not a name regex.

Order tokens have edges (below): to the unit that issued them, split by slot, and to their
target unit. Links between consecutive orders (next/previous) are left out at first; add them
if movement along queued waypoint paths comes out poorly.

The spawn decoder's own order tokens (`heads._encode_ord_tokens`, added in `acd223d`) can read
the trunk's order tokens instead, so input and output share one representation.

## Edges

An edge is a learned bias per edge type and attention head, added to the attention score
between two tokens (`trunk.py`, `space_bias`). It multiplies that pair's unnormalized
attention weight by `e^b`. A per-edge-type sharpness factor (`α_e · score + b_e`) is possible
but not planned.

| Edge (both directions) | Between | Source | Status |
|---|---|---|---|
| unit ↔ order, slot 0 | unit and its current order | engine orders | new |
| unit ↔ order, slot 1 | unit and its next order | engine orders | new |
| unit ↔ order, slot 2+ | unit and later orders | engine orders | new |
| order ↔ target | order and the unit it targets | order `target_unit_tag` | new; replaces `ord0↔tgt` between units |
| fighting ↔ target | unit and its engaged target | `engaged_target_tag` | kept |
| child ↔ parent | passenger and transport, worker and gas building | engine passenger list (`inside` 1); worker inferred inside a gas building from its gather order (`inside` 2) | kept |
| producer ↔ rally | structure, egg or cocoon and its rally point | engine `rally_targets` | new |
| rally ↔ target | rally point and the unit it targets | rally `tag` | new |
| building ↔ add-on | Barracks/Factory/Starport token and its Tech Lab or Reactor token | engine `add_on_tag` on the building: an exact link, nothing inferred from position | new; replaces today's "has an add-on" bit |

The add-on edge lets a researching Tech Lab know which building it belongs to, and the
building know which add-on it has. Some of what an add-on does already shows up on the
building itself: with a Tech Lab, the Barracks's available abilities include Marauder; with a
Reactor, two of its orders progress at once.

The slot-split unit ↔ order edges let the model learn directly that the front of the queue
matters more (a larger slot-0 bias), on top of the slot embedding and progress. Starting the
slot-0 bias slightly positive builds that prior in.

## Rally tokens

A rally is a standing order: every unit that comes out gets it as its first order. It has the
same parts as an order (a point, and optionally a target unit), so it is built the same way:

```
rally token = E_rally[slot] + W_own · owner bits + type emb of the producer      slot 0 units, 1 workers
position    = rally point (RoPE2D), the target unit's position when it targets one
edges       = producer ↔ rally, rally ↔ target unit
```

No ability embedding: the engine does not report which ability set the rally, and the slot
already says what it is for. The slot keeps the order-queue shape (a capped slot index), so a
ruleset that reports queued rally points needs no new design.

What the engine reports (30–250 games, own units, 2026-11-25):

- Hatchery, Lair, Hive: 2 rallies (units and workers); about 15% of Hatchery rows show only 1.
  Everything else with a rally has exactly 1: town halls, production structures, eggs and
  cocoons, Bunker, Nydus, and a few Zealots, Stalkers, Archons and High Templar (probably
  warp-ins and merges, not checked).
- Decoded through the rebuilt index (5.0.14, 740 games): a mean of 6.9 rally points per frame
  per view, p50 5, p99 25, max 77; orders mean 66.3, p99 193, max 710. (An earlier figure of
  0.7 came from raw delta-encoded reads.) Half the rallies target a unit (mostly mineral
  patches for worker rallies), half a point.
- Eggs inherit the Hatchery's rally when a larva morphs.
- **Queued rallies are chained but not reported.** A queued right-click on an egg keeps the
  egg's one reported rally unchanged, yet the hatched unit comes out with both points as move
  orders (an Overlord egg reported rally (95,157); the Overlord hatched with Move (95,157),
  Move (77,139), the second being the queued click). Queued right-clicks on structures also
  leave one reported rally (a Gateway kept its rally at x=87), which fits either "structures
  don't chain" or "they chain and hide it like eggs"; to be tested in game (shift-rally a
  Barracks or CC twice, train a unit, read its first orders). Where waypoints are hidden, they
  exist only in the replay's actions; the model has to carry them in memory from the command
  until the unit appears.
  Rally hotkey commands are rarely queued (4 of 675 in 60 games); most rallies are set by
  right-click.
- A morphing cocoon (Overlord to Overseer) carries chained moves as ordinary orders
  (`[morph, move, move]`), so it gets order tokens, not rallies.

## Upgrade tokens

One token per upgrade a player has started, in the player set and the same spatial attention.
Units take upgrades into account by attending to them; nothing is applied to the data.

```
upgrade token = Linear(concat(E_upgrade[id], 1 − progress, complete, owner bits))
```

- `1 − progress` because bfloat16 resolves values near 1 only to about 0.004; `complete` because
  "now active" is a threshold a linear map of progress can't express.
- Leveled upgrades (Infantry Weapons 1/2/3) are separate upgrade ids, so they need nothing
  special.
- Open: RoPE2D position for tokens with no place on the map (follow whatever the player and
  global tokens do).

Upgrades are not an L0 input today (`vocab.upgrade_slot` and `n_upgrades` are unused).

## Actions

Unchanged except the ability key: right-click stays Smart plus its target, and the model learns
what it resolves to. The action encoder looks up `E_abil` by raw engine id (converted from
link and command index through the ruleset's table) instead of separate family and button
embeddings.

## Data changes this needs

1. Autocast defaults from game data (above).
2. Drop `prod_*` from the loader, the encoder, the queue head and its loss; the inspector's
   production display filters orders instead.
3. Per-ruleset ability keys: raw engine id everywhere; replace the 4096 clip.
4. Order tokens: per-order rows with slot, progress, target point or target unit, and edges.
5. Add-on edges from `add_on_tag`.
6. `cargo_slot` from the engine passenger list order, not row order; full `display` and `cloak`
   one-hot ranges.
7. Upgrade state per player per frame (started, progress, complete).
8. Rally tokens: per-rally rows with slot, point, target unit, and edges (the Arrow files
   already hold `rally_x`, `rally_y`, `rally_target`).

## Build decisions (2026-11-26)

Settled with the user before building; they override the sections above where they differ.

1. **Reference tables:** one table per kind, indexed by raw engine id. A load-time check fails
   the run if two of its rulesets give one id different meanings (within 5.0.14 all 10 rulesets
   agree; 4134–4137 exist only in some). Per-ruleset offsets wait for a run that mixes
   conflicting rulesets (5.0.17 differs at 22 ids).
2. **Upgrade tokens: completed upgrades only,** from the tracker (`up_*`, both players, which
   matches the merged two-view sample). Research in progress is already an order token (the
   research ability plus its progress). Token = `Linear(E_upgrade[id]) + W_own · owner bits`.
3. **Order and rally tokens are spatial only** (`t_mask = 0`, like effects), built at anchor
   frames: they have no identity that is stable across frames.
4. **Gated pooling per pair, not dense:** gather `q[unit]` and `k, v[ability]` at the real
   (unit, ability) pairs, sigmoid, scale, `index_add`. Same math as the masked matmul, sized by
   real counts. The dense version was ~310 MB per intermediate at training batch sizes (the
   encoder sees 9 x 56 = 504 frames per batch, not 224).
5. **Output heads stay as they are, minimally adapted:** orders carry both the raw id (for
   `E_abil`) and the vocab index (for the queue and spawn heads); the available-ability head
   grows from 4096 to 4160 columns; the queue head loses its 8 production slots; display and
   cloak heads get 5 classes (they truncated 4 to 3 as well).
6. **Effects use owner bits** instead of the unit owner embedding they borrowed.
7. **Actions are unchanged** (family and button embeddings stay). Autocast still uses `E_abil`:
   toggles convert (link, command) to a raw id through `ability_links.json`.
8. **State inputs not covered above:** keep `z`, the `inside` one-hots, `alive` and log
   `buff_max`; drop `engaged >= 0` and `parent_row >= 0` (edges carry them); HP and shields as
   `log1p` of the absolute amount; the 5x5 terrain patch stays for now.
9. **Sizes:** reference tables 64 wide, encoder width 128, 4 pooling heads, `d_k` 32.
10. **Edges:** stacked pointer types (9, so 18 directed bias rows per head) instead of 3
    hard-coded pointers.
11. The `tubelet = 1` path keeps working but is not tuned.
12. **Index rebuild:** fix `build_index` reading delta-encoded `u_owner` (own units' last frame
    up to 63 frames early, so they dropped out of windows), and store per-frame order and rally
    counts so the token budget counts the new tokens.
13. **Old checkpoints are incompatible:** the strict-load test is skipped until a new run
    exists; the inspector refuses a checkpoint whose encoder keys are missing.
14. The spawn decoder keeps its own order tokens for now.

Autocast defaults come from the season balance mod in the Battle.net cache (for 5.0.14
`fe419789`), merged over core..void, reading both `Flags AutoCast/AutoCastOn` and the
`InfoArray` `AutoBuild/AutoBuildOn` form (Carrier and Brood Lord hangars).

## What was built (2026-11-26)

Commits: bb7166c (index owner fix, order/rally counts), 88a7c75 (autocast defaults,
`RulesetIds`), b182448 (loader fields), fc2a294 (stacked pointer edges), a51ee45 (unit
encoder, order/rally/upgrade tokens), 3810890 (heads, losses, inspector, tests), a4cd5c0.

- **Index.** `build_index` read delta-encoded `u_owner`, so 567,596 of 578,435 own units in
  5.0.14 had a last frame up to 63 frames early (0.77% of own unit-frames left out of windows).
  All 932 games_v3 indexes are rebuilt; they now carry per-frame `nord`/`nrally` counts, and
  the `--tokens` budget adds the per-window peak of both views' orders plus rallies. Upgrade
  tokens and padding of each set to 16 are not budgeted (about 30–60 tokens a window).
- **Autocast defaults** come from `scripts/pipeline/build_autocast_defaults.py`, which layers
  every mod in the ruleset's dependency list from the Battle.net cache and cross-checks against
  `allow_autocast`. Two rulesets whose season mod is not cached (95299_7d65b914,
  95299_d9ca6f6d; not in games_v3) are skipped and raise if used. Toggles are converted with
  `RulesetIds.raw_ability` and apply to every unit in the selection, as before.
- **Table sizes:** abilities 4160, units 2048, upgrades 320; the loader range-checks all three.
- **Unit encoder:** cargo_slot is a one-hot over slots 1–16 (0 = all zeros); the terrain
  patch keeps its own MLP, added before stage 1; stage 1 is mlp(128+64+64 → 128), the pools
  are 4 heads × 32, stage 2 mlp(128+128+1+128+1 → 128). No biases inside per-item sums; gate
  bias starts at +3 per head; each token type has its own owner-bits Linear.
- **Upgrade tokens** are spatial-only (t_mask 0), like orders and rallies, rebuilt each anchor.
- **Edges:** `EDGE_TYPES` = engaged, parent, ord0_target, addon, then the order and rally
  types (9 in all, 18 bias rows). The old unit-level ord0 → target edge is gone; the order
  token's own target edge replaces it.
- **Inspector:** refuses old checkpoints (61 encoder tensors); the CLI warns and runs an
  untrained model. Production cards show only Train/Research/AddOns/UpgradeTo/Morph abilities
  (display only); research names now come from the tracker upgrade names.
- **`data/` in `.gitignore`** also matched `src/cosmicstar/worldmodel/data/`; `splits.py`,
  `data/__init__.py` and `ruleset_ids.py` were never committed before and are now force-added.

Measured (20 windows of 5.0.14, 224 frames, tubelet 4): trunk T per tubelet 585 → 739 mean,
844 → 1132 max. Per anchor frame: orders mean 108 (max 251), rallies 11, upgrades 3.7 (max 18).
Order slots seen go only to 3. Default run config, compiled: no OOM, 1.7–2.1 s a pass (about
5.7 s an update vs 5.06), 19.5 GB allocated, 22.3 GB reserved, 25–26 GB host RAM; about 5.25
windows a pass vs 5.86. Causality test clean at tubelet 4 and 1; ZvZ/PvP/TvT gradient audit
finite.

Known gaps: add-ons under construction have no add-on link; no test perturbs an upgrade
token at an anchor (the test game has none). Passengers: fixed 2026-11-26, see "Units inside".

## Units inside (2026-11-26)

A unit inside a transport is not in the observation's unit list (0 of 937,485
passenger-frames in 80 views); it exists only in its transport's list, as the engine's
`PassengerUnit`: tag, type, health, shield, energy and their maxima. The extractor kept only
id, type and HP, and the index counted only frames on the map, so a unit inside for a whole
window had no row (about half the passenger entries in one sample).

- **Rows.** `build_index` counts a passenger's frames in the list as its own, and records each
  stint inside (`pst_*`) with the unit's last frame on the map before it.
- **Every value of the token, by source:**

  | Source | Values |
  |---|---|
  | live, passenger list | type, HP, shield, energy, max HP and shield (layout 4) |
  | live, the transport | x, y, z, terrain patch, `inside` 1, parent edge, cargo slot |
  | live, the replay | owner, perspective, control groups, autocast |
  | live, abilities query by passenger tag (layout 4) | available abilities |
  | copied from the last frame on the map | facing, build, contents, cloak, display, flags, cargo used, upgrade levels |
  | null | weapon cooldown, buffs and their timers, on-screen flag, engaged target |
  | empty | orders, rallies, add-on |

- **Null** (`game_store.UNKNOWN`): the value is 0 and a bit per kind is set, in the state
  vector, so the bit's weights are the learned null embedding. The buff and ability pools get
  a learned `unknown` vector, separate from `none` (an empty set). A null value is no loss
  target at either end of a pair (REG channels, the on-screen flag bit, the buff set, the
  engaged bit and pointer, the ability set). Workers inside a gas building get the same nulls.
  Views extracted before layout 4 also null shield and energy (`vitals`) and abilities.
- **The abilities query** answers for passengers, in a query of its own so a refusal can't
  empty the units on the map: 20,320 of 20,320 lookups in 3 games of 5.0.14 answered with
  the right type, live (Stim appears at its research's loop inside a Bunker or Medivac; Attack
  in a Bunker, not in a Medivac; a Cyclone's Lock On returns when loading breaks the lock).
  Not caught: an ability on cooldown while inside (none in 120 games).
- **Not in the API at all:** a Widow Mine's reload, on the map or inside: its attack (2099) is
  listed whenever it is burrowed, no buff shows and `weapon_cooldown` is 0. The model has to
  infer it from the mine firing.
- **Autocast toggles** reach only the selected units whose available abilities list the
  ability at the toggle's loop (a unit not on the map then keeps it).

## Checks before building

- **Blank rows in the Arrow views (resolved):** not blank. Unit columns are delta-encoded within
  each 64-frame batch, so a raw read returns 0 for any unchanged value. Counts that filtered on
  raw `u_type` / `u_owner` (including the rally-per-type table) saw only changed rows; redo them
  through `game_store`.
- **Auto-acquired targets:** whether a unit that acquires a target on its own gets an Attack
  order on it. A direct read suggested yes (83 of 92 engaged own units had an attack order,
  none had no order); confirm through the loader.
- **Order-token count** per frame on real rows, to size the extra attention cost.

- **Passenger order** (checked on 80 games, 2026-11-25): the engine's passenger list is in load
  order (a new passenger lands at the end in 2,191 of 2,224 loads; the 33 others, several units
  loaded in one frame, are still to look at), and plain unloads take the front of the list
  (2,917 of 2,945; the 28 others line up with single-unit drops). Not yet checked: a Nydus,
  which may not report its contents as passengers at all.
- **Single-unit drop in the replay:** an `SCmdEvent` on `MedivacTransport`, `WarpPrismTransport`,
  `BunkerTransport` or `OverlordTransport`, button 3, with the passenger's replay tag in
  `m_data.Data`. All 38 such commands found that passenger in the transport's engine list on
  that frame, 28 of them not at the front, so the player picked which one. Today
  `replay_actions.py` reads `m_data.Data` as "no target" and drops the tag; it should become a
  unit target (the passenger) so the action points at the passenger token. `que5` cancels also
  carry a small number in `m_data.Data`, probably the queue item; not looked at yet.

## Open

- **Structure rally chains:** whether CCs, Barracks and the like chain shift-rallies (user
  testing in game).
- **Rally slots:** whether a Hatchery's 2-item list is always units then workers, and which one a
  1-item Hatchery list holds; if the order is not fixed, the slot needs another source.
- **Owner bits beyond 1v1:** team games need one bit per player position (up to 8), and allies
  may need their own treatment; out of scope while training is 1v1.
- **Effect, player and global tokens:** not reviewed yet.
- **Sizes:** reference table size, heads, `d_k`, MLP widths.
- **Re-extraction for layout 4** (passenger fields, passenger abilities, `energy_max`): the
  extractor is changed and tested on 2 games (4 views, 131–259 s a view, same frames and rows
  as layout 3; passenger shields and energy live, e.g. a High Templar in a prism 131 → 200
  energy), the corpus is not re-extracted yet.
- **`abilities_queried` is false in every view extracted before 2026-11-26:** the extractor
  queried once more after the game ended and counted the refusal as a failure (fixed). Nothing
  may trust that flag on old views; the loader doesn't.
- **Recalling the selected control group:** whether it resets the active subgroup (the
  tracker assumes it does; replays don't log it).
- **Widow Mine reload:** hidden in the API (see "Units inside").

## Deferred

- **Terrain and pathing.** Position stays as sine and cosine features. The 5x5 terrain patch
  needs revisiting: routing around an obstacle depends on terrain far from the unit, and the
  model would have to learn the engine's pathfinding over more than a short horizon.
- **Output heads and losses**, including the available-ability head (which will score the
  batch's `E_abil` columns instead of 4096 classes).
- **Production tech as player-level tokens**, if the model needs it beyond the buildings it
  can see.
- **Lobby options** as game tokens (mods like PatchesSC set starting workers, supply and
  resources per game).
- **The game-data embedding generator** (a transformer over the ruleset's catalogs, possibly
  pre-trained on game data from every build, which costs nothing).

## Rejected

| Idea | Why not |
|---|---|
| Small transformers per unit over its lists | ragged sets of 5–40 items keep the GPU memory-bound; a gated sum gets most of the value |
| Fixed-width slots for available abilities | the set has no order, so each ability would be learned per slot; up to 22 for workers |
| Ability tokens per player, availability as edges | hundreds of extra tokens per frame for information a pooled lookup carries |
| Splitting abilities into kinds from `abildata.xml` classes | hand-made processing; the gate learns which abilities matter |
| Canonical ability keys across patches | hard to get right and keep current; the generator should align them |
| Applying upgrades to the data and re-embedding | reproduces engine logic; upgrade tokens plus attention instead |
| Resolving right-click into move/rally/gather by hand | reproduces engine logic; mixed selections are untested |
| One pooled token per queue | loses each order's target, slot and place |
| Softmax for the pools | renormalizes away absence, hides the count, NaN on empty sets |
| A raw progress dimension cut from the embedding | a single unscaled number is easily drowned; concatenate and project instead |
