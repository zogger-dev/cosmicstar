"""The physics model's input tokens: one per unit row, per effect, per player and the
window's global token, per order in a unit's queue, per rally point, per completed
upgrade, and one per action. Each kind has its own encoder; units, orders, rallies and
upgrades look their ids up in one set of reference tables (see EntityEncoder).

Units, effects, globals and actions come as tokens [B, F, n, d]; orders, rallies and
upgrades as flat lists [n, d], one row per item of the batch's lists. Masking and the
layout of the sequence are the physics encoder's."""

import math

import torch
from torch import nn

from ..core.constants import (
    C_GROUPS,
    EFF_WAVES,
    N_BUFF_IDS,
    N_EFFECT_IDS,
    N_RAW_ABILITY_IDS,
    N_RAW_UNIT_IDS,
    N_UPGRADE_IDS,
)
from ..data.action_tokens import (
    C_ACTION,
    N_ACT_KINDS,
    N_GROUP_OPS,
    N_GROUPS,
    N_REMOVE,
    N_SUBGROUPS,
)
from ..data.game_store import C_LIVE, I, N_CARGO, ORD_SLOTS, UNK, UNKNOWN
from ..nn.layers import mlp

PLY_IN_IDX = (0, 1, 10, 11, 12)  # player token inputs: minerals, vespene, cam_x, cam_y, cam_ok
# 7 macroscopic counts read out via detached probe (warp_gate_count at 8 excluded)
PLY_PROBE_IDX = (2, 3, 4, 5, 6, 7, 9)
# a row's place: sin and cos of x and y at wavelengths from 1 to 256 map units
MAP_WAVES = 8
N_FLAGS = 16  # flags, flags2 bits
# the flag bits a unit's state keeps: hallucinated, powered, active, blip, on screen.
# Flying and burrowed are in the type, cloaked and snapshot in the cloak and display
# one-hots, selected in control group bit 10
STATE_FLAG_BITS = (3, 5, 8, 9, 10)
# numbers per row, see unit_state: 12 scalars, display 1..4, cloak 0..4, inside 1 and
# 2, not alive, flags, unknown (game_store.UNKNOWN), control groups, cargo slot
# 1..N_CARGO, owner, perspective, place
C_STATE = (
    12
    + 4
    + 5
    + 3
    + len(STATE_FLAG_BITS)
    + len(UNKNOWN)
    + C_GROUPS
    + N_CARGO
    + 2
    + 2
    + 4 * MAP_WAVES
)
STENCIL = 5  # 5 x 5 local 1-cell terrain/pathing/creep/visibility patch per unit
C_TERRAIN = 2 + (2 + C_LIVE) * STENCIL * STENCIL


def effect_numbers(b):
    """[B, F, X, 2 + 2 * EFF_WAVES]: radius, and age in loops as log and as sin and cos
    at wavelengths from 4 to 1024 loops, so a delay such as a storm's ticks or a bile's
    landing reads exactly at any age."""
    age = b["eff_age"].float() if "eff_age" in b else torch.zeros_like(b["eff_radius"])
    w = (
        2
        * math.pi
        / torch.logspace(
            math.log10(4.0), math.log10(1024.0), EFF_WAVES, device=age.device
        )
    )
    a = age[..., None] * w
    return torch.cat(
        [b["eff_radius"][..., None], torch.log1p(age)[..., None] / 8, a.sin(), a.cos()],
        -1,
    ).to(b["eff_radius"].dtype)


def owner_bits(o):
    """[..., 2] one bit per player position from owner indices (0, 1, 2 neutral):
    [1, 0] player 0, [0, 1] player 1, [0, 0] neutral. Positions are swapped per sample,
    so neither bit carries a bias."""
    return torch.stack([o == 0, o == 1], -1)


def unit_state(b):
    """[B, F, R, C_STATE] what changes about a unit during a game, scaled. What its type
    fixes (maximum HP, radius, ranges) comes from E_unit, and upgrade levels from the
    upgrade tokens."""
    n = b["num"]
    B, F_, R = b["mask"].shape
    g = lambda k: n[..., I[k]]
    bm = g("buff_max")
    log = lambda x, s=8.0: torch.log1p(x.clamp(min=0)) / s
    one = [
        log(g("hp")),  # absolute amounts: the maximum is the type's
        log(g("shield")),
        g("energy") / 200,
        1 - g("build"),  # left to go: bfloat16 is fine near 0, where completion is
        log(g("contents")),
        g("facing").sin(),
        g("facing").cos(),
        g("weapon_cooldown").clamp(min=0) / 32,
        g("cargo_used") / 8,
        (g("buff_remain") / bm.clamp(min=1)) * (bm > 0),
        log(bm),
        g("z") / 16,
    ]
    # the engine's enums as reported: display 1 visible, 2 snapshot, 3 hidden, 4
    # placeholder; cloak 0 unknown, 1 cloaked, 2 detected, 3 not cloaked, 4 allied
    one += [(g("display") == k) for k in (1, 2, 3, 4)]
    one += [(g("cloak") == k) for k in range(5)]
    one += [b["inside"] == 1, b["inside"] == 2, ~b["alive"]]
    bits = g("flags").long() | (g("flags2").long() << 8)
    one += [(bits >> i) & 1 for i in STATE_FLAG_BITS]
    # a null per value the engine doesn't report inside a transport or gas building:
    # the loader zeroes the value, so this bit's weights are its learned embedding
    one += list(b["unk"].unbind(-1))
    # a passenger's place in its transport's list, which is load order
    slot = b["cargo_slot"][..., None] == torch.arange(1, N_CARGO + 1, device=n.device)
    who = torch.cat(
        [
            owner_bits(b["owner"])[:, None].expand(B, F_, R, 2).to(n.dtype),
            b["view"][:, None, None].expand(B, F_, R, 2).to(n.dtype),  # whose view
        ],
        -1,
    )
    # where on the map, in map units: wavelengths from 1 to 256 map units
    w = (
        2
        * math.pi
        / torch.logspace(math.log10(1.0), math.log10(256.0), MAP_WAVES, device=n.device)
    )
    place = [b[k][..., None].float() * w for k in ("x", "y")]
    place = [f(a) for a in place for f in (torch.sin, torch.cos)]
    return torch.cat(
        [torch.stack([x.to(n.dtype) for x in one], -1)]
        + [x.to(n.dtype) for x in (b["groups"], slot, who, *place)],
        -1,
    )


def unit_terrain(b):
    """[B, F, R, C_TERRAIN]: 5 x 5 local 1-cell terrain height slope, playability, and
    live visibility/creep/pathable/buildable stencil around each unit's (x, y)."""
    B, F_, R = b["mask"].shape
    dt, dev = b["num"].dtype, b["num"].device
    sg, lg = b["static_grid"], b["grid"]
    gh, gw = sg.shape[1:3]
    gx = b["x"].float() - b["origin"][:, 0:1, None].float()
    gy = b["y"].float() - b["origin"][:, 1:2, None].float()
    ix, iy = gx.floor().long(), gy.floor().long()
    fx = (gx - (ix.float() + 0.5)).to(dt)
    fy = (gy - (iy.float() + 0.5)).to(dt)
    r = STENCIL // 2
    d1 = torch.arange(-r, r + 1, device=dev)
    dy, dx = torch.meshgrid(d1, d1, indexing="ij")
    K = STENCIL * STENCIL
    yy = (iy[..., None] + dy.reshape(-1)).clamp(0, gh - 1)
    xx = (ix[..., None] + dx.reshape(-1)).clamp(0, gw - 1)
    flat = yy * gw + xx
    sg_flat = sg[..., [0, 2]].reshape(B, gh * gw, 2)
    s_idx = flat.reshape(B, F_ * R * K)[..., None].expand(-1, -1, 2)
    s_patch = torch.gather(sg_flat, 1, s_idx).view(B, F_, R, K, 2)
    h_raw = s_patch[..., 0].to(dt)
    ctr = K // 2
    is_ctr = torch.arange(K, device=dev) == ctr
    h_feat = torch.where(
        is_ctr,
        h_raw / 255.0,
        (h_raw - h_raw[..., ctr : ctr + 1]) / 32.0,
    )
    play = s_patch[..., 1].to(dt)
    if lg.ndim == 4:
        picked = torch.gather(
            lg.reshape(B * F_, gh * gw), 1, flat.reshape(B * F_, R * K)
        )
        shifts = torch.arange(C_LIVE, device=dev, dtype=torch.int32)
        live = (
            ((picked.to(torch.int32)[..., None] >> shifts) & 1)
            .view(B, F_, R, K * C_LIVE)
            .to(dt)
        )
    else:
        lg_flat = lg.reshape(B * F_, gh * gw, C_LIVE)
        l_idx = flat.reshape(B * F_, R * K)[..., None].expand(-1, -1, C_LIVE)
        live = torch.gather(lg_flat, 1, l_idx).view(B, F_, R, K * C_LIVE).to(dt)
    return torch.cat([fx[..., None], fy[..., None], h_feat, play, live], -1)


class ActionEncoder(nn.Module):
    """[B, F, A, d]: one token per action, the sum of its parts' embeddings through an
    MLP. Owns the player embedding the global encoder shares."""

    def __init__(self, avocab, d):
        super().__init__()
        self.kind = nn.Embedding(N_ACT_KINDS, d)
        self.family = nn.Embedding(avocab.n_families, d, padding_idx=0)
        self.button = nn.Embedding(avocab.n_buttons, d, padding_idx=0)
        self.tkind = nn.Embedding(4, d)
        self.group = nn.Embedding(N_GROUPS, d, padding_idx=0)
        self.gop = nn.Embedding(N_GROUP_OPS, d, padding_idx=0)
        self.remove = nn.Embedding(N_REMOVE, d, padding_idx=0)
        self.subgroup = nn.Embedding(N_SUBGROUPS, d, padding_idx=0)
        self.num = mlp(C_ACTION, d)
        self.mix = mlp(d, d)
        self.player = nn.Embedding(2, d)

    def forward(self, b):
        n = (
            self.kind(b["act_kind"])
            + self.family(b["act_family"])
            + self.button(b["act_button"])
            + self.tkind(b["act_tkind"])
            + self.group(b["act_group"])
            + self.gop(b["act_gop"])
            + self.remove(b["act_remove"])
            + self.subgroup(b["act_subgroup"])
            + self.num(b["act_num"])
            + self.player(b["act_player"])
        )
        return self.mix(n)


class RefTables(nn.Module):
    """E_unit, E_abil, E_buff and E_upgrade: one learned row per raw engine id, all
    `ref_d` wide. Every consumer looks rows up here, so an ability is one vector whether
    a unit can cast it, has it on autocast or has it queued."""

    def __init__(self, ref_d):
        super().__init__()
        self.d = ref_d
        self.unit = nn.Embedding(N_RAW_UNIT_IDS, ref_d)
        self.abil = nn.Embedding(N_RAW_ABILITY_IDS, ref_d)
        self.buff = nn.Embedding(N_BUFF_IDS, ref_d)
        self.upgrade = nn.Embedding(N_UPGRADE_IDS, ref_d)


def sum_items(items, at, n):
    """[n, ...] the sum of each index's items: items [k, ...], at [k] in 0..n-1."""
    return items.new_zeros((n,) + items.shape[1:]).index_add(0, at, items)


class GatedPool(nn.Module):
    """[N, heads * dk] a set per token, pooled with a query from the token: each item
    weighted by its own sigmoid gate, so an absent item adds exactly nothing, the count
    stays in the sum and an empty set gives the learned 'none' vector, not NaN. A set
    the engine doesn't report (unknown) gives a learned 'unknown' vector instead: none
    and unknown are different statements. Computed per real (token, item) pair, sized
    by the item count."""

    def __init__(self, d, ref_d, heads, dk):
        super().__init__()
        self.heads, self.dk = heads, dk
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, heads * dk, bias=False)
        self.k = nn.Linear(ref_d, heads * dk, bias=False)
        self.v = nn.Linear(ref_d, heads * dk, bias=False)
        # the gate starts open, so the pool starts as a plain sum
        self.gate_bias = nn.Parameter(torch.full((heads,), 3.0))
        self.none = nn.Parameter(torch.zeros(heads * dk))
        nn.init.normal_(self.none, std=0.02)
        self.unknown = nn.Parameter(torch.zeros(heads * dk))
        nn.init.normal_(self.unknown, std=0.02)

    def forward(self, h, at, e, unknown=None):
        """h [N, d] tokens, at [k] each item's token, e [k, ref_d] the items' rows,
        unknown [N] bool or None -> (pooled [N, heads * dk], item count [N])."""
        N, H, dk = h.shape[0], self.heads, self.dk
        q = self.q(self.norm(h)).view(N, H, dk)[at]
        k, v = self.k(e).view(-1, H, dk), self.v(e).view(-1, H, dk)
        gate = torch.sigmoid(
            (q * k.to(q.dtype)).sum(-1) / math.sqrt(dk) + self.gate_bias.to(q.dtype)
        )
        pooled = sum_items((gate[..., None] * v.to(q.dtype)).flatten(1), at, N)
        cnt = sum_items(torch.ones_like(at, dtype=torch.float32), at, N)
        pooled = pooled + self.none.to(pooled.dtype) * (cnt == 0)[:, None]
        if unknown is not None:
            u = unknown[:, None]
            pooled = torch.where(u, self.unknown.to(pooled.dtype), pooled)
        return pooled, cnt


class UnitEncoder(nn.Module):
    """[B, F, R, d]: one token per unit row, in two stages so the pools are conditioned
    on the unit. Stage 1 reads its state, local 5x5 1-cell terrain patch, type (E_unit)
    and autocast set (a plain sum: 0-2 items, every one matters); stage 2 adds the gated
    pools of its available abilities and its buffs, with their counts. Orders are tokens
    of their own; pointers (engaged, container, add-on) are attention edges."""

    def __init__(self, d, refs, pool_heads, pool_dk):
        super().__init__()
        self.refs = refs  # shared with the order, rally and upgrade encoders
        ref_d, w = refs.d, pool_heads * pool_dk
        self.state = nn.Linear(C_STATE, d)
        self.terrain = mlp(C_TERRAIN, d)
        # W_ac: on autocast and castable now (W_av, in the pool) are different vectors
        # of one ability
        self.autocast = nn.Linear(ref_d, ref_d, bias=False)
        self.stage1 = mlp(d + 2 * ref_d, d)
        self.avail = GatedPool(d, ref_d, pool_heads, pool_dk)
        self.buffs = GatedPool(d, ref_d, pool_heads, pool_dk)
        self.stage2 = mlp(d + 2 * w + 2, d)

    def _dense(self, b, auto):
        """Stage 1, h_u [B, F, R, d]; auto [B, F, R, ref_d] the summed autocast set."""
        s = self.state(unit_state(b)) + self.terrain(unit_terrain(b))
        t = self.refs.unit(b["rtype"])
        return self.stage1(torch.cat([s, t.to(s.dtype), auto.to(s.dtype)], -1))

    def forward(self, b):
        B, F_, R = b["mask"].shape
        N = B * F_ * R
        abil = self.refs.abil
        auto = sum_items(self.autocast(abil(b["auto_abil"])), b["auto_at"], N)
        h = self._dense(b, auto.view(B, F_, R, -1)).reshape(N, -1)
        unk = b["unk"].reshape(N, -1).bool()
        avail, n_avail = self.avail(
            h, b["ab_at"], abil(b["ab_id"]), unk[:, UNK["abilities"]]
        )
        buffs, n_buffs = self.buffs(
            h, b["buff_at"], self.refs.buff(b["buff_id"]), unk[:, UNK["buffs"]]
        )
        tok = self.stage2(
            torch.cat(
                [
                    h,
                    avail.to(h.dtype),
                    torch.log1p(n_avail)[:, None].to(h.dtype),
                    buffs.to(h.dtype),
                    torch.log1p(n_buffs)[:, None].to(h.dtype),
                ],
                -1,
            )
        )
        return tok.view(B, F_, R, -1)


def _item_row(b, at):
    """(batch index, frame, row) of flat (b * F + f) * R + r list indices."""
    F_, R = b["mask"].shape[1:]
    return at // (F_ * R), (at // R) % F_, at % R


class OrderEncoder(nn.Module):
    """[n, d]: one token per order in a unit's queue: its ability (E_abil), its place
    in the queue (8 and later share a row), work left and whether it targets a unit,
    and the issuing unit's owner. Production is an ordinary order."""

    def __init__(self, d, refs):
        super().__init__()
        self.refs = refs
        self.abil = nn.Linear(refs.d, d, bias=False)
        self.slot = nn.Embedding(ORD_SLOTS, d)
        self.num = mlp(2, d)
        self.owner = nn.Linear(2, d, bias=False)
        self.kind = nn.Parameter(torch.zeros(d))  # the token type
        nn.init.normal_(self.kind, std=0.02)

    def forward(self, b):
        bi, _, r = _item_row(b, b["ord_at"])
        left = b["ord_left"]
        num = torch.stack([left, b["ord_has_tgt"].to(left.dtype)], -1)
        return (
            self.abil(self.refs.abil(b["ord_abil_raw"]))
            + self.slot(b["ord_slot9"])
            + self.num(num)
            + self.owner(owner_bits(b["owner"][bi, r]).to(left.dtype))
            + self.kind
        )


class RallyEncoder(nn.Module):
    """[n, d]: one token per rally point: its slot (units, workers), the producer's
    owner and type (E_unit). No ability: the engine doesn't report which one set it."""

    def __init__(self, d, refs):
        super().__init__()
        self.refs = refs
        self.slot = nn.Embedding(ORD_SLOTS, d)
        self.owner = nn.Linear(2, d, bias=False)
        self.producer = nn.Linear(refs.d, d, bias=False)
        self.kind = nn.Parameter(torch.zeros(d))  # the token type
        nn.init.normal_(self.kind, std=0.02)

    def forward(self, b):
        bi, f, r = _item_row(b, b["rally_at"])
        return (
            self.slot(b["rally_slot"])
            + self.owner(owner_bits(b["owner"][bi, r]).to(self.kind.dtype))
            + self.producer(self.refs.unit(b["rtype"][bi, f, r]))
            + self.kind
        )


class UpgradeEncoder(nn.Module):
    """[n, d]: one token per upgrade a player has completed: E_upgrade and the player.
    Units take upgrades into account by attending to them."""

    def __init__(self, d, refs):
        super().__init__()
        self.refs = refs
        self.upgrade = nn.Linear(refs.d, d, bias=False)
        self.owner = nn.Linear(2, d, bias=False)
        self.kind = nn.Parameter(torch.zeros(d))  # the token type
        nn.init.normal_(self.kind, std=0.02)

    def forward(self, b):
        return (
            self.upgrade(self.refs.upgrade(b["upg_id"]))
            + self.owner(owner_bits(b["upg_player"]).to(self.kind.dtype))
            + self.kind
        )


class EffectEncoder(nn.Module):
    """[B, F, X, d]: one token per effect of a frame: its type, owner bits, radius, age,
    and optional viewer embedding."""

    def __init__(self, d):
        super().__init__()
        self.effect = nn.Embedding(N_EFFECT_IDS, d)
        self.num = nn.Linear(2 + 2 * EFF_WAVES, d)
        self.owner = nn.Linear(2, d, bias=False)

    def forward(self, b, player=None):
        num = effect_numbers(b)
        out = (
            self.effect(b["eff_type"])
            + self.owner(owner_bits(b["eff_owner"]).to(num.dtype))
            + self.num(num)
        )
        if player is not None and "eff_view" in b:
            out = out + player(b["eff_view"])
        return out


class GlobalEncoder(nn.Module):
    """[B, F, 3, d]: the window's global token (who sees the state, the map's size) and
    one token per player (race, bank + camera inputs, which player: the action encoder's
    player embedding). Unit-derived macro counts never enter the player token."""

    def __init__(self, d, player):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, d))
        self.view = nn.Linear(2, d)  # which players see the state: [1, 1] for physics
        self.map_wh = nn.Linear(2, d)
        self.race = nn.Embedding(4, d)
        self.ply_num = mlp(len(PLY_IN_IDX), d)
        self.player = player  # shared with ActionEncoder
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, b):
        B, F_ = b["mask"].shape[:2]
        p = (
            self.ply_num(b["ply_num"][..., PLY_IN_IDX])
            + self.race(b["players"])[:, None]
            + self.player.weight[None, None]
        )
        c = (self.cls + self.view(b["view"]) + self.map_wh(b["half"] / 100))[
            :, None
        ].expand(B, F_, -1)
        return torch.cat([c[:, :, None], p], 2)


class EntityEncoder(nn.Module):
    """Every entity token of a window: globals [B, F, 3, d], units [B, F, R, d],
    effects [B, F, X, d], and orders, rallies and upgrades [n, d]. Units, orders,
    rallies and upgrades share the reference tables; players read the action encoder's
    player embedding."""

    def __init__(self, d, actions, ref_d=64, pool_heads=4, pool_dk=32):
        super().__init__()
        self.refs = RefTables(ref_d)
        self.globals = GlobalEncoder(d, actions.player)
        self.units = UnitEncoder(d, self.refs, pool_heads, pool_dk)
        self.effects = EffectEncoder(d)
        self.orders = OrderEncoder(d, self.refs)
        self.rallies = RallyEncoder(d, self.refs)
        self.upgrades = UpgradeEncoder(d, self.refs)
        self.use_eff_view = False

    def forward(self, b):
        ply = self.globals.player if self.use_eff_view else None
        return (
            self.globals(b),
            self.units(b),
            self.effects(b, ply),
            self.orders(b),
            self.rallies(b),
            self.upgrades(b),
        )
