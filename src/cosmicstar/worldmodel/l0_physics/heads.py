"""Grounded next-tubelet prediction heads for units, queues, births, AoE effects, and recipients."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..core.constants import C_GROUPS, N_BUFF_IDS, N_EFFECT_IDS, N_RAW_ABILITY_IDS
from ..data.game_store import NEUTRAL, PROD, QUEUE
from ..nn.attention import Heads, PairAttend
from ..nn.layers import mlp
from ..nn.rope import ROPE_SHORTEST, RoPE2D, cos_sin, rotate
from .encoders import N_FLAGS, I
from .trunk import GRID, N_CODES, pointer_pairs

# Active SC2 unit flag bits out of N_FLAGS = 16:
#   u_flags  (0..6): FLYING, BURROWED, IN_CARGO, POWERED, HALLUCINATION, DETECTOR, RADAR
#   u_flags2 (8..10): ACTIVE, BLIP, ONSCREEN (bit 10 kept so the model tracks camera
#                     movement and player visual attention)
# NOTE: Unused engine padding bits (7, 11, 12, 13, 14, 15) are dropped from loss
# scoring for now; RowHead.flags retains width N_FLAGS = 16 for checkpoint stability.
ACTIVE_FLAG_BITS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)
REG_ALWAYS_VALID = ("contents", "facing", "z")  # valid even on fog-of-war SNAPSHOT rows

MAX_BIRTHS, MARGIN = 64, 2  # birth count classes; extra queries per frame
MAX_EFF_SPAWNS, EFF_MARGIN = 24, 2  # spawned AoE count classes; extra queries per step
N_EFF_SPAWN_TYPES = 16  # raw SC2 EffectData ids 0..12
MAX_EFF_DOTS = 12  # 1 for circle AoEs, up to 11 for LurkerSpines/ThermalLances rays
N_PTRS = 2 + QUEUE  # engaged, parent, ord[0..QUEUE-1]


class RowHead(nn.Module):
    """A row's token -> its raw fields at some frame. One head, shared by rows and birth
    queries, with zero-initialized signed f_src copy/flip residual gates on unit
    transitions."""

    def __init__(self, d, n_units, n_abilities, rope_lo: float = ROPE_SHORTEST):
        super().__init__()
        self.unit, self.inside = nn.Linear(d, n_units), nn.Linear(d, 3)
        self.alive = nn.Linear(d, 1)
        nn.init.constant_(self.alive.bias, -5.0)
        self.reg = nn.Linear(d, 2 + len(REG))
        self.flags, self.display, self.cloak = (
            nn.Linear(d, N_FLAGS),
            nn.Linear(d, 4),
            nn.Linear(d, 4),
        )
        self.slot = nn.Embedding(QUEUE + PROD, d)
        self.anc_abil_emb = nn.Embedding(n_abilities, d)
        self.anc_reg_proj = mlp(4, d)
        self.slot_heads = max(1, min(4, d // 32))
        self.slot_dh = d // self.slot_heads
        self.slot_n1 = nn.LayerNorm(d)
        self.slot_qkv = nn.Linear(d, 3 * d)
        self.slot_o = nn.Linear(d, d)
        self.slot_n2 = nn.LayerNorm(d)
        self.slot_mix = mlp(d, d, 2 * d)
        self.slot_abil = nn.Linear(d, n_abilities)
        self.abil_shift = nn.Linear(d, (QUEUE + PROD) * (QUEUE + PROD))
        nn.init.zeros_(self.abil_shift.weight)
        nn.init.zeros_(self.abil_shift.bias)
        self.reg_route = nn.Linear(d, QUEUE + PROD + 1)
        self.reg_route_diag = nn.Linear(d, QUEUE + PROD)
        nn.init.zeros_(self.reg_route_diag.weight)
        nn.init.zeros_(self.reg_route_diag.bias)
        self.slot_reg = nn.Linear(
            d, 4
        )  # order target dx, dy, whether it has one; progress
        self.buffs, self.groups = nn.Linear(d, N_BUFF_IDS), nn.Linear(d, C_GROUPS)
        self.bits = nn.Linear(d, 3)  # has an add-on, an engaged target, a rally point
        self.rally = nn.Linear(d, 2)
        self.abilities = nn.Linear(d, N_RAW_ABILITY_IDS)
        # Signed zero-init f_src residual gates (>0 reinforces stay, <0 flips/suppresses)
        self.stay_type = nn.Linear(d, 1)
        self.stay_inside = nn.Linear(d, 1)
        self.stay_display = nn.Linear(d, 1)
        self.stay_cloak = nn.Linear(d, 1)
        self.stay_flags = nn.Linear(d, N_FLAGS)
        self.stay_groups = nn.Linear(d, C_GROUPS)
        self.stay_bits = nn.Linear(d, 3)
        self.stay_buffs = nn.Linear(d, N_BUFF_IDS)
        self.stay_abilities = nn.Linear(d, 1)
        self.rally_keep = nn.Linear(d, 1)
        self.rally_delta = nn.Linear(d, 2)
        for m_s in (
            self.stay_type,
            self.stay_inside,
            self.stay_display,
            self.stay_cloak,
            self.stay_flags,
            self.stay_groups,
            self.stay_bits,
            self.stay_buffs,
            self.stay_abilities,
            self.rally_keep,
            self.rally_delta,
        ):
            nn.init.zeros_(m_s.weight)
            nn.init.zeros_(m_s.bias)
        self.ptr_q = nn.Embedding(
            N_PTRS, d
        )  # engaged target, container, each order's target
        ptr_dh = max(4, (d // 4) * 4)
        self.ptr_mix = mlp(d, d)
        self.ptr_qh = nn.Linear(d, ptr_dh, bias=False)
        self.ptr_kh = nn.Linear(d, ptr_dh, bias=False)
        self.ptr_none = nn.Linear(d, 1)  # column R: "no target (-1)"
        self.ptr_rope = RoPE2D(ptr_dh, lo=rope_lo, hi=256.0)
        self.ptr_shift = nn.Linear(d, N_PTRS * N_PTRS)
        nn.init.zeros_(self.ptr_shift.weight)
        nn.init.zeros_(self.ptr_shift.bias)

    def forward(self, x):
        return dict(
            type=self.unit(x),
            inside=self.inside(x),
            alive=self.alive(x).squeeze(-1),
            reg=self.reg(x),
            flags=self.flags(x),
            display=self.display(x),
            cloak=self.cloak(x),
            buffs=self.buffs(x),
            groups=self.groups(x),
            bits=self.bits(x),
            rally=self.rally(x),
        )

    def predict_next(
        self,
        x,
        typ_fp,
        ins_fp,
        disp_fp,
        cloak_fp,
        flags_fp,
        grp_fp,
        bits_fp,
        buffs_fp,
        rf_fp,
    ):
        """Decode next-tubelet unit state with signed f_src copy/flip residual gates."""
        n_u = self.unit.out_features
        typ_l = self.unit(x).float().scatter_add(
            1, typ_fp.long().clamp(0, n_u - 1)[:, None], self.stay_type(x).float()
        )
        ins_l = self.inside(x).float().scatter_add(
            1, ins_fp.long().clamp(0, 2)[:, None], self.stay_inside(x).float()
        )
        disp_l = self.display(x).float().scatter_add(
            1, disp_fp.long().clamp(0, 3)[:, None], self.stay_display(x).float()
        )
        cloak_l = self.cloak(x).float().scatter_add(
            1, cloak_fp.long().clamp(0, 3)[:, None], self.stay_cloak(x).float()
        )
        flags_l = self.flags(x).float() + self.stay_flags(x).float() * (
            2.0 * flags_fp.float() - 1.0
        )
        grp_l = self.groups(x).float() + self.stay_groups(x).float() * (
            2.0 * grp_fp.float() - 1.0
        )
        bits_l = self.bits(x).float() + self.stay_bits(x).float() * (
            2.0 * bits_fp.float() - 1.0
        )
        buffs_l = self.buffs(x).float() + self.stay_buffs(x).float() * (
            2.0 * buffs_fp.float() - 1.0
        )
        rally_fresh = self.rally(x).float()
        keep_r = torch.sigmoid(self.rally_keep(x).float())
        rally_cont = (
            keep_r * rf_fp[:, 1:3].float()
            + (1.0 - keep_r) * rally_fresh
            + self.rally_delta(x).float()
        )
        rally_p = torch.where((rf_fp[:, 0:1] > 0), rally_cont, rally_fresh)
        return dict(
            type=typ_l,
            inside=ins_l,
            alive=self.alive(x).squeeze(-1).float(),
            reg=self.reg(x).float(),
            flags=flags_l,
            display=disp_l,
            cloak=cloak_l,
            buffs=buffs_l,
            groups=grp_l,
            bits=bits_l,
            rally=rally_p,
        )

    def predict_abilities(self, x, src_ab=None):
        logits = self.abilities(x).float()
        if src_ab is not None:
            logits = logits + self.stay_abilities(x).float() * (
                2.0 * src_ab.float() - 1.0
            )
        return logits

    def slots(self, x, anc_abil=None, anc_reg=None):
        N, S_q, d = len(x), QUEUE + PROD, x.shape[-1]
        h = x[:, None] + self.slot.weight[None].to(x.dtype)
        if anc_abil is not None and anc_reg is not None and N > 0:
            anc_in = torch.cat(
                [anc_reg[..., :3], 1.0 - anc_reg[..., 3:4]], dim=-1
            ).to(x.dtype)
            h = h + self.anc_abil_emb(anc_abil) + self.anc_reg_proj(anc_in)
            sq, sk, sv = (
                self.slot_qkv(self.slot_n1(h))
                .view(N, S_q, 3, self.slot_heads, self.slot_dh)
                .permute(2, 0, 3, 1, 4)
            )
            sa = F.scaled_dot_product_attention(sq, sk, sv)
            h = h + self.slot_o(sa.transpose(1, 2).reshape(N, S_q, d))
        y = h + self.slot_mix(self.slot_n2(h))
        logits = self.slot_abil(y).float()
        if anc_abil is not None and N > 0:
            shift = self.abil_shift(x).float().view(N, S_q, S_q)
            idx = anc_abil[:, None, :].expand(-1, S_q, -1)
            logits = logits.scatter_add(2, idx, shift)
        delta_reg = self.slot_reg(y).float()
        if anc_reg is not None and N > 0:
            rt_logits = self.reg_route(y).float()
            diag_idx = torch.arange(S_q, device=x.device)[None, :, None].expand(
                N, S_q, 1
            )
            rt_logits = rt_logits.scatter_add(
                2, diag_idx, self.reg_route_diag(x).float()[..., None]
            )
            w = F.softmax(rt_logits, dim=-1)
            routed = torch.einsum("nsm,nmc->nsc", w[..., :S_q], anc_reg.float())
            reg_out = routed + delta_reg
        else:
            reg_out = delta_reg
        return logits, reg_out

    def pointers(self, x, rows, xy_q=None, xy_k=None, now_ptr=None):
        """x [N, d] tokens, rows [N, R, d] their tubelets' rows -> [N, N_PTRS, R + 1]
        scores of each pointer over unit rows 0..R-1 plus column R ("no target (-1)"),
        combining RoPE2D spatial target selection and gated routing from the anchor
        frame's existing pointers (keep / queue-shift / aggro / clear)."""
        R = rows.shape[1]
        q_in = self.ptr_mix(x[:, None] + self.ptr_q.weight[None])
        none_logit = self.ptr_none(q_in).squeeze(-1).float()[..., None]
        if R > 0:
            q = self.ptr_qh(q_in)
            k = self.ptr_kh(rows)
            if xy_q is not None and xy_k is not None:
                q = self.ptr_rope.rotate(
                    q[:, None], self.ptr_rope.angles(xy_q[:, None])
                ).squeeze(1)
                k = self.ptr_rope.rotate(
                    k[:, None], self.ptr_rope.angles(xy_k)
                ).squeeze(1)
            row_logits = torch.einsum("npd,nrd->npr", q, k).float() / math.sqrt(
                q.shape[-1]
            )
            logits = torch.cat([row_logits, none_logit], dim=-1)
        else:
            logits = none_logit
        if now_ptr is not None and len(x) > 0:
            shift = self.ptr_shift(x).float().view(len(x), N_PTRS, N_PTRS)
            idx = torch.where((now_ptr >= 0) & (now_ptr < R), now_ptr, R)[
                :, None, :
            ].expand(-1, N_PTRS, -1)
            logits = logits.scatter_add(2, idx, shift)
        return logits


# regressed as change, scaled: (name, divisor); static unit-table constants excluded
REG_LEGACY_NAMES = (
    "hp",
    "shield",
    "energy",
    "build",
    "contents",
    "harvesters",
    "ideal_harvesters",
    "hp_max",
    "shield_max",
    "weapon_cooldown",
    "cargo_used",
    "buff_remain",
    "facing",
    "radius",
    "cargo_max",
    "buff_max",
    "detect_range",
    "radar_range",
    "atk_up",
    "arm_up",
    "shd_up",
    "z",
)
REG = (
    ("hp", 100.0),
    ("shield", 100.0),
    ("energy", 50.0),
    ("build", 0.1),
    ("contents", 100.0),
    ("harvesters", 4.0),
    ("hp_max", 100.0),
    ("shield_max", 100.0),
    ("weapon_cooldown", 8.0),
    ("cargo_used", 4.0),
    ("buff_remain", 50.0),
    ("facing", 1.0),
    ("buff_max", 50.0),
    ("atk_up", 1.0),
    ("arm_up", 1.0),
    ("shd_up", 1.0),
    ("z", 1.0),
)


def _rope_ptr_logits(q_lin, k_lin, x, mem, q_cs, k_cs, dh_s: int):
    """Content + relative `RoPE2D` pointer dot-product logits `[K, n, T]`."""
    qv = q_lin(x)
    kv = k_lin(mem)
    qs = rotate(qv[..., -dh_s:][:, None], q_cs).squeeze(1)
    ks = rotate(kv[..., -dh_s:][:, None], k_cs).squeeze(1)
    qv = torch.cat([qv[..., :-dh_s], qs], dim=-1)
    kv = torch.cat([kv[..., :-dh_s], ks], dim=-1)
    return torch.einsum("kqd,ktd->kqt", qv, kv).float() / math.sqrt(qv.shape[-1])


class _CountAttnPool(nn.Module):
    """Multi-query cross-attention pooler from global context g_ctx [B, M, d] over
    [self-sink, rows, acts, optional effs, optional ords], zero-initialized at output."""

    def __init__(self, d, heads=4, n_queries=4):
        super().__init__()
        self.H = heads
        self.Q = n_queries
        self.dh = max(8, d // heads)
        inner = self.H * self.dh
        self.q_emb = nn.Embedding(n_queries, d)
        self.kind = nn.Embedding(5, d)  # 0: sink, 1: row, 2: act, 3: eff, 4: ord
        self.qn = nn.LayerNorm(d)
        self.kn = nn.LayerNorm(d)
        self.q = nn.Linear(d, inner, bias=False)
        self.kv = nn.Linear(d, 2 * inner, bias=False)
        self.out = mlp(n_queries * inner, d, 2 * d)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(
        self,
        g_ctx,
        r_mem=None,
        rmask=None,
        a_mem=None,
        amask=None,
        e_mem=None,
        emask=None,
        o_mem=None,
        omask=None,
    ):
        B, M, d = g_ctx.shape
        BM = B * M
        dt = (
            torch.get_autocast_dtype("cuda")
            if g_ctx.is_cuda and torch.is_autocast_enabled("cuda")
            else g_ctx.dtype
        )
        g_f = g_ctx.reshape(BM, d).to(dt)
        q_in = g_f[:, None] + self.q_emb.weight[None].to(dt)
        sink = g_f[:, None] + self.kind.weight[0].to(dt)
        mem_parts = [sink]
        mask_parts = [torch.ones(BM, 1, dtype=torch.bool, device=g_ctx.device)]
        if r_mem is not None and rmask is not None and r_mem.shape[2] > 0:
            mem_parts.append(
                r_mem.reshape(BM, -1, d).to(dt) + self.kind.weight[1].to(dt)
            )
            mask_parts.append(rmask.reshape(BM, -1))
        if a_mem is not None and amask is not None and a_mem.shape[2] > 0:
            mem_parts.append(
                a_mem.reshape(BM, -1, d).to(dt) + self.kind.weight[2].to(dt)
            )
            mask_parts.append(amask.reshape(BM, -1))
        if e_mem is not None and emask is not None and e_mem.shape[2] > 0:
            mem_parts.append(
                e_mem.reshape(BM, -1, d).to(dt) + self.kind.weight[3].to(dt)
            )
            mask_parts.append(emask.reshape(BM, -1))
        if o_mem is not None and omask is not None and o_mem.shape[2] > 0:
            mem_parts.append(
                o_mem.reshape(BM, -1, d).to(dt) + self.kind.weight[4].to(dt)
            )
            mask_parts.append(omask.reshape(BM, -1))
        mem = torch.cat(mem_parts, dim=1)
        mmask = torch.cat(mask_parts, dim=1)
        q = self.q(self.qn(q_in)).view(BM, self.Q, self.H, self.dh).transpose(1, 2)
        k, v = (
            self.kv(self.kn(mem))
            .view(BM, -1, 2, self.H, self.dh)
            .permute(2, 0, 3, 1, 4)
        )
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mmask[:, None, None])
        pooled = attn.transpose(1, 2).reshape(BM, self.Q * self.H * self.dh)
        return self.out(pooled).view(B, M, d).to(g_ctx.dtype)


class _SpawnDecoderBase(nn.Module):
    """Shared coarse-to-fine `RoPE2D` query decoder for `BirthHead` and `EffSpawnHead`,
    attending over unit rows, map cells, globals, transition actions, and `f_src` unit
    order-queue targets (`ord_txy`)."""

    def __init__(
        self,
        d: int,
        n_max: int,
        margin: int,
        n_abilities: int,
        n_glob: int = 3,
        rope_lo: float = ROPE_SHORTEST,
    ):
        super().__init__()
        self.d = d
        self.dh = min(32, d)
        self.H = max(1, d // self.dh)
        inner = self.H * self.dh
        n_s_heads = max(1, self.H // 2)
        self.dh_s = max(4, ((n_s_heads * self.dh) // 4) * 4)
        self.rope = RoPE2D(self.dh_s, lo=rope_lo, hi=256.0)
        self.pos_fourier = mlp(self.dh_s, d)

        self.glob_proj = mlp(n_glob * d, d, 2 * d)
        self.row_cnt_gate = nn.Linear(d, 1)
        self.row_cnt_feat = nn.Linear(d, d)
        nn.init.constant_(self.row_cnt_gate.bias, -3.0)
        nn.init.zeros_(self.row_cnt_feat.weight)
        nn.init.zeros_(self.row_cnt_feat.bias)
        self.act_cnt_gate = nn.Linear(d, 1)
        self.act_cnt_feat = nn.Linear(d, d)
        nn.init.constant_(self.act_cnt_gate.bias, -3.0)
        nn.init.zeros_(self.act_cnt_feat.weight)
        nn.init.zeros_(self.act_cnt_feat.bias)
        self.ord_cnt_gate = nn.Linear(d, 1)
        self.ord_cnt_feat = nn.Linear(d, d)
        nn.init.constant_(self.ord_cnt_gate.bias, -3.0)
        nn.init.zeros_(self.ord_cnt_feat.weight)
        nn.init.zeros_(self.ord_cnt_feat.bias)

        self.cnt_pool = _CountAttnPool(d, heads=4, n_queries=4)
        self.count = mlp(d, n_max)
        self.query = nn.Embedding(n_max + margin, d)
        self.kind_tag = nn.Embedding(5, d)  # 0: row, 1: cell, 2: glob, 3: act, 4: ord
        self.ord_abil_in = nn.Embedding(n_abilities, d)
        self.ord_slot_in = nn.Embedding(QUEUE, d)
        self.ord_feat_in = mlp(4, d)

        self.anc_q = nn.Linear(d, d)
        self.anc_k = nn.Linear(d, d)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    dict(
                        sn=nn.LayerNorm(d),
                        sqkv=nn.Linear(d, 3 * inner),
                        so=nn.Linear(inner, d),
                        cn=nn.LayerNorm(d),
                        kn=nn.LayerNorm(d),
                        cq=nn.Linear(d, inner),
                        ckv=nn.Linear(d, 2 * inner),
                        co=nn.Linear(inner, d),
                        fn=nn.LayerNorm(d),
                        ff=mlp(d, d, 4 * d),
                    )
                )
                for _ in range(2)
            ]
        )
        self.out_norm = nn.LayerNorm(d)
        self.real = nn.Linear(d, 1)
        self.owner = nn.Linear(d, 2)
        self.cell_q, self.cell_k = nn.Linear(d, d), nn.Linear(d, d)
        self.act_q, self.act_k = nn.Linear(d, d), nn.Linear(d, d)
        self.ord_q, self.ord_k = nn.Linear(d, d), nn.Linear(d, d)

    def _pos_cs_and_emb(self, txy: torch.Tensor, half: torch.Tensor, dt: torch.dtype):
        lead = txy.shape[:-2]
        T = txy.shape[-2]
        N_b = math.prod(lead)
        if T == 0 or N_b == 0:
            cs = txy.new_zeros((*lead, T, self.dh_s // 2, 2), dtype=dt)
            emb = txy.new_zeros((*lead, T, self.d), dtype=dt)
            return cs, emb
        xy_map = (
            txy.detach().reshape(N_b, T, 2).float()
            * half.detach().reshape(N_b, 1, 2).float()
        )
        cs = cos_sin(self.rope.angles(xy_map))
        emb = self.pos_fourier(cs.flatten(-2).to(dt)).view(*lead, T, self.d)
        return cs.view(*lead, T, self.dh_s // 2, 2), emb

    def _encode_ord_tokens(
        self, ord_rows, ord_abil, ord_slot, ord_feat, omask, o_pos, dt, add_tag=True
    ):
        n_ab = self.ord_abil_in.num_embeddings
        om_d = omask[..., None].to(dt)
        o_mem = (
            ord_rows.to(dt)
            + (
                self.ord_abil_in(ord_abil.long().clamp(0, n_ab - 1)).to(dt)
                + self.ord_slot_in(ord_slot.long().clamp(0, QUEUE - 1)).to(dt)
                + self.ord_feat_in(ord_feat.to(dt))
                + o_pos
            )
            * om_d
        )
        if add_tag:
            o_mem = o_mem + self.kind_tag.weight[4].to(dt)
        return o_mem

    def _pool_count_ctx(
        self,
        glob,
        rows,
        rmask,
        half,
        acts=None,
        amask=None,
        anc_txy=None,
        aplaced=None,
        act_txy=None,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
        e_mem=None,
        emask=None,
    ):
        dt = (
            torch.get_autocast_dtype("cuda")
            if rows.is_cuda and torch.is_autocast_enabled("cuda")
            else rows.dtype
        )
        g_ctx = self.glob_proj(glob.flatten(2))
        r_mem = rows
        if rows.shape[2] > 0:
            gate = torch.sigmoid(self.row_cnt_gate(rows)) * rmask[..., None].to(
                rows.dtype
            )
            g_ctx = g_ctx + (gate * self.row_cnt_feat(rows)).sum(2)
            if anc_txy is not None:
                _, r_pos = self._pos_cs_and_emb(anc_txy, half, dt)
                r_mem = rows.to(dt) + r_pos * rmask[..., None].to(dt)
        a_mem = acts
        if acts is not None and amask is not None and acts.shape[2] > 0:
            agate = torch.sigmoid(self.act_cnt_gate(acts)) * amask[..., None].to(
                acts.dtype
            )
            g_ctx = g_ctx + (agate * self.act_cnt_feat(acts)).sum(2)
            if act_txy is not None and aplaced is not None:
                _, a_pos = self._pos_cs_and_emb(act_txy, half, dt)
                a_mem = acts.to(dt) + a_pos * aplaced[..., None].to(dt)
        o_mem = None
        if (
            ord_rows is not None
            and omask is not None
            and ord_txy is not None
            and ord_rows.shape[2] > 0
        ):
            _, o_pos = self._pos_cs_and_emb(ord_txy, half, dt)
            o_mem = self._encode_ord_tokens(
                ord_rows, ord_abil, ord_slot, ord_feat, omask, o_pos, dt, add_tag=False
            )
            ogate = torch.sigmoid(self.ord_cnt_gate(o_mem.to(rows.dtype))) * omask[
                ..., None
            ].to(rows.dtype)
            g_ctx = g_ctx + (ogate * self.ord_cnt_feat(o_mem.to(rows.dtype))).sum(2)
        g_ctx = g_ctx + self.cnt_pool(
            g_ctx,
            r_mem=r_mem,
            rmask=rmask,
            a_mem=a_mem,
            amask=amask,
            e_mem=e_mem,
            emask=emask,
            o_mem=o_mem,
            omask=omask,
        )
        return self.count(g_ctx)

    def _run_decoder(
        self,
        glob,
        rows,
        rmask,
        cells,
        anc_txy,
        cell_txy,
        half,
        acts,
        amask,
        aplaced,
        act_txy,
        n,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
        extra_mem=None,
        extra_mask=None,
        extra_cs=None,
        extra_txy=None,
    ):
        K, R, _ = rows.shape
        S, G = cells.shape[1], glob.shape[1]
        dev = rows.device
        dt = (
            torch.get_autocast_dtype("cuda")
            if rows.is_cuda and torch.is_autocast_enabled("cuda")
            else rows.dtype
        )
        rows_d, cells_d, glob_d = rows.to(dt), cells.to(dt), glob.to(dt)
        g_ctx = self.glob_proj(glob_d.flatten(1))
        x = g_ctx[:, None] + self.query.weight[:n][None].to(dt)

        r_cs, r_pos = self._pos_cs_and_emb(anc_txy, half, dt)
        c_cs, c_pos = self._pos_cs_and_emb(cell_txy, half, dt)
        r_mem = rows_d + r_pos * rmask[..., None].to(dt) + self.kind_tag.weight[0].to(dt)
        c_mem = cells_d + c_pos + self.kind_tag.weight[1].to(dt)
        g_mem = glob_d + self.kind_tag.weight[2].to(dt)
        g_cs = c_cs.new_zeros((K, G, self.dh_s // 2, 2))
        g_cs[..., 0] = 1.0

        c_mask = torch.ones((K, S), dtype=torch.bool, device=dev)
        g_mask = torch.ones((K, G), dtype=torch.bool, device=dev)
        g_unplaced = torch.zeros((K, G), dtype=torch.bool, device=dev)

        mem_parts = [r_mem, c_mem, g_mem]
        mask_parts = [rmask, c_mask, g_mask]
        placed_parts = [rmask, c_mask, g_unplaced]
        cs_parts = [r_cs, c_cs, g_cs]

        sp_mem_parts = [c_mem]
        sp_mask_parts = [c_mask]
        sp_txy_parts = [cell_txy.float()]
        if R > 0:
            sp_mem_parts.append(r_mem)
            sp_mask_parts.append(rmask)
            sp_txy_parts.append(anc_txy.float())

        a_mem, a_cs = None, None
        if acts is not None and acts.shape[1] > 0:
            a_cs, a_pos = self._pos_cs_and_emb(act_txy, half, dt)
            a_mem = (
                acts.to(dt)
                + a_pos * aplaced[..., None].to(dt)
                + self.kind_tag.weight[3].to(dt)
            )
            mem_parts.append(a_mem)
            mask_parts.append(amask)
            placed_parts.append(aplaced)
            cs_parts.append(a_cs)
            sp_mem_parts.append(a_mem)
            sp_mask_parts.append(aplaced)
            sp_txy_parts.append(act_txy.float())

        o_mem, o_cs = None, None
        if (
            ord_rows is not None
            and omask is not None
            and ord_txy is not None
            and ord_rows.shape[1] > 0
        ):
            o_cs, o_pos = self._pos_cs_and_emb(ord_txy, half, dt)
            o_mem = self._encode_ord_tokens(
                ord_rows, ord_abil, ord_slot, ord_feat, omask, o_pos, dt, add_tag=True
            )
            mem_parts.append(o_mem)
            mask_parts.append(omask)
            placed_parts.append(omask)
            cs_parts.append(o_cs)
            sp_mem_parts.append(o_mem)
            sp_mask_parts.append(omask)
            sp_txy_parts.append(ord_txy.float())

        if extra_mem is not None and extra_mask is not None and extra_mem.shape[1] > 0:
            mem_parts.append(extra_mem)
            mask_parts.append(extra_mask)
            placed_parts.append(extra_mask)
            cs_parts.append(extra_cs)
            sp_mem_parts.append(extra_mem)
            sp_mask_parts.append(extra_mask)
            sp_txy_parts.append(extra_txy.float())

        mem = torch.cat(mem_parts, dim=1)
        mmask = torch.cat(mask_parts, dim=1)
        mem_placed = torch.cat(placed_parts, dim=1)
        mem_cs = torch.cat(cs_parts, dim=1)

        sp_mem = torch.cat(sp_mem_parts, dim=1)
        sp_mask = torch.cat(sp_mask_parts, dim=1)
        sp_txy = torch.cat(sp_txy_parts, dim=1)

        inner = self.H * self.dh
        q_cs = None
        for lyr_i, lyr in enumerate(self.layers):
            sq, sk, sv = (
                lyr["sqkv"](lyr["sn"](x))
                .view(K, n, 3, self.H, self.dh)
                .permute(2, 0, 3, 1, 4)
            )
            sa = F.scaled_dot_product_attention(sq, sk, sv, is_causal=True)
            x = x + lyr["so"](sa.transpose(1, 2).reshape(K, n, inner))

            cq_raw = lyr["cq"](lyr["cn"](x))
            ck_raw, cv_raw = lyr["ckv"](lyr["kn"](mem)).chunk(2, dim=-1)
            if lyr_i > 0 and q_cs is not None:
                cq_s = rotate(cq_raw[..., -self.dh_s :][:, None], q_cs).squeeze(1)
                ck_s = rotate(ck_raw[..., -self.dh_s :][:, None], mem_cs).squeeze(
                    1
                ) * mem_placed[..., None].to(ck_raw.dtype)
                cq_raw = torch.cat([cq_raw[..., : -self.dh_s], cq_s], dim=-1)
                ck_raw = torch.cat([ck_raw[..., : -self.dh_s], ck_s], dim=-1)

            cq = cq_raw.view(K, n, self.H, self.dh).transpose(1, 2)
            ck = ck_raw.view(K, -1, self.H, self.dh).transpose(1, 2)
            cv = cv_raw.view(K, -1, self.H, self.dh).transpose(1, 2)
            ca = F.scaled_dot_product_attention(
                cq, ck, cv, attn_mask=mmask[:, None, None]
            )
            x = x + lyr["co"](ca.transpose(1, 2).reshape(K, n, inner))
            x = x + lyr["ff"](lyr["fn"](x))

            if lyr_i == 0:
                anc_l = (
                    torch.einsum(
                        "kqd,kmd->kqm", self.anc_q(x), self.anc_k(sp_mem)
                    ).float()
                    / math.sqrt(self.d)
                ).masked_fill(~sp_mask[:, None], -1e4)
                pos_0_txy = torch.einsum(
                    "kqm,kmp->kqp", F.softmax(anc_l, dim=-1), sp_txy
                )
                # Detach before high-frequency RoPE2D angles (lo = 1/8 -> ~5000 rad/txy
                # Jacobian); pos_0_txy is supervised directly via Smooth-L1 instead.
                pos_0_map = pos_0_txy.detach() * half.detach()[:, None].float()
                q_cs = cos_sin(self.rope.angles(pos_0_map))

        x = self.out_norm(x)
        return x, pos_0_txy, q_cs, r_mem, r_cs, c_mem, c_cs, a_mem, a_cs, o_mem, o_cs


class BirthHead(_SpawnDecoderBase):
    """Per tubelet, predicts how many non-Larva player units appear in `(f_src, f_tgt]`,
    then decodes queries via coarse-to-fine `RoPE2D` cross-attention over unit rows,
    map cells, globals, transition actions, and `f_src` order-queue targets (`ord_txy`)."""

    def __init__(
        self,
        d,
        heads,
        head,
        n_abilities: int,
        n_glob: int = 3,
        rope_lo: float = ROPE_SHORTEST,
    ):
        super().__init__(d, MAX_BIRTHS, MARGIN, n_abilities, n_glob=n_glob, rope_lo=rope_lo)
        self.init_stat = nn.Linear(d, 4)
        self.parent_q, self.parent_k, self.no_parent = (
            nn.Linear(d, d),
            nn.Linear(d, d),
            nn.Linear(d, 1),
        )
        self.pos_rel = nn.Linear(d, 2)
        self.pos_cell_rel = nn.Linear(d, 2)
        nn.init.zeros_(self.pos_rel.weight)
        nn.init.zeros_(self.pos_rel.bias)
        nn.init.zeros_(self.pos_cell_rel.weight)
        nn.init.zeros_(self.pos_cell_rel.bias)
        self.head = [head]

    def predict_count(
        self,
        glob,
        rows,
        rmask,
        half,
        acts=None,
        amask=None,
        anc_txy=None,
        aplaced=None,
        act_txy=None,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
    ):
        return self._pool_count_ctx(
            glob,
            rows,
            rmask,
            half,
            acts=acts,
            amask=amask,
            anc_txy=anc_txy,
            aplaced=aplaced,
            act_txy=act_txy,
            ord_rows=ord_rows,
            ord_abil=ord_abil,
            ord_slot=ord_slot,
            ord_feat=ord_feat,
            omask=omask,
            ord_txy=ord_txy,
        )

    def forward(
        self,
        glob,
        rows,
        rmask,
        cells,
        anc_txy,
        cell_txy,
        half,
        acts,
        amask,
        aplaced,
        act_txy,
        n,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
        need_fields=True,
        grad_ckpt=False,
    ):
        K, R, _ = rows.shape
        has_act = acts is not None and acts.shape[1] > 0
        has_ord = (
            ord_rows is not None
            and omask is not None
            and ord_txy is not None
            and ord_rows.shape[1] > 0
        )
        if not need_fields:
            from torch.utils.checkpoint import checkpoint

            use_ckpt = (
                grad_ckpt
                and torch.is_grad_enabled()
                and any(p.requires_grad for p in self.parameters())
            )
            chunk = 256
            reals = []
            for s in range(0, K, chunk):
                e = min(K, s + chunk)
                sl = slice(s, e)

                def _step_real(g_, r_, c_, ac_, or_, _sl=sl):
                    x_c = self._run_decoder(
                        g_,
                        r_,
                        rmask[_sl],
                        c_,
                        anc_txy[_sl],
                        cell_txy[_sl],
                        half[_sl],
                        ac_ if has_act else None,
                        amask[_sl] if has_act else None,
                        aplaced[_sl] if has_act else None,
                        act_txy[_sl] if has_act else None,
                        n,
                        ord_rows=or_ if has_ord else None,
                        ord_abil=ord_abil[_sl] if has_ord else None,
                        ord_slot=ord_slot[_sl] if has_ord else None,
                        ord_feat=ord_feat[_sl] if has_ord else None,
                        omask=omask[_sl] if has_ord else None,
                        ord_txy=ord_txy[_sl] if has_ord else None,
                    )[0]
                    return self.real(x_c).squeeze(-1)

                ac_arg = acts[sl] if has_act else rows[sl, :0, :0]
                or_arg = ord_rows[sl] if has_ord else rows[sl, :0, :0]
                if use_ckpt:
                    reals.append(
                        checkpoint(
                            _step_real,
                            glob[sl],
                            rows[sl],
                            cells[sl],
                            ac_arg,
                            or_arg,
                            use_reentrant=False,
                        )
                    )
                else:
                    reals.append(_step_real(glob[sl], rows[sl], cells[sl], ac_arg, or_arg))
            return None, torch.cat(reals, dim=0), None, None, None, None, None

        (
            x,
            pos_0_txy,
            q_cs,
            r_mem,
            r_cs,
            c_mem,
            c_cs,
            a_mem,
            a_cs,
            o_mem,
            o_cs,
        ) = self._run_decoder(
            glob,
            rows,
            rmask,
            cells,
            anc_txy,
            cell_txy,
            half,
            acts,
            amask,
            aplaced,
            act_txy,
            n,
            ord_rows=ord_rows,
            ord_abil=ord_abil,
            ord_slot=ord_slot,
            ord_feat=ord_feat,
            omask=omask,
            ord_txy=ord_txy,
        )
        real = self.real(x).squeeze(-1)
        owner = self.owner(x)
        init_stat = self.init_stat(x)
        if R > 0:
            par_r = _rope_ptr_logits(
                self.parent_q, self.parent_k, x, r_mem, q_cs, r_cs, self.dh_s
            ).masked_fill(~rmask[:, None], -1e4)
        else:
            par_r = x.new_zeros((K, n, 0), dtype=torch.float32)
        parent = torch.cat([par_r, self.no_parent(x).float()], -1)
        p_par = F.softmax(parent, dim=-1)
        w_par, w_nopar = p_par[..., :R], p_par[..., R:]
        par_xy = (
            torch.einsum("kqr,krp->kqp", w_par, anc_txy.float())
            if R > 0
            else x.new_zeros((K, n, 2), dtype=torch.float32)
        )

        np_logits = [
            _rope_ptr_logits(self.cell_q, self.cell_k, x, c_mem, q_cs, c_cs, self.dh_s)
        ]
        np_txy = [cell_txy.float()]
        if a_mem is not None and a_mem.shape[1] > 0:
            a_logits = _rope_ptr_logits(
                self.act_q, self.act_k, x, a_mem, q_cs, a_cs, self.dh_s
            ).masked_fill(~aplaced[:, None], -1e4)
            np_logits.append(a_logits)
            np_txy.append(act_txy.float())
        if o_mem is not None and o_mem.shape[1] > 0:
            o_logits = _rope_ptr_logits(
                self.ord_q, self.ord_k, x, o_mem, q_cs, o_cs, self.dh_s
            ).masked_fill(~omask[:, None], -1e4)
            np_logits.append(o_logits)
            np_txy.append(ord_txy.float())
        w_np = F.softmax(torch.cat(np_logits, dim=-1), dim=-1)
        nopar_xy = torch.einsum("kqm,kmp->kqp", w_np, torch.cat(np_txy, dim=1))

        pos = (
            par_xy
            + (1.0 - w_nopar) * self.pos_rel(x).float()
            + w_nopar * (nopar_xy + self.pos_cell_rel(x).float())
        )
        return x, real, pos, pos_0_txy, parent, owner, init_stat


def _eff_age_features(age, omega):
    """Exact loop-age features [..., 18]: log1p(age)/6, age/300, and 8-band sin/cos."""
    ag = age.float().clamp(min=0.0)
    ang = ag[..., None] * omega
    return torch.cat(
        [
            torch.log1p(ag)[..., None] / 6.0,
            (ag / 300.0)[..., None],
            ang.sin(),
            ang.cos(),
        ],
        dim=-1,
    )


class EffPersistHead(nn.Module):
    """Per active effect token at f_src: predicts whether it persists to f_tgt and its
    normalized 2D displacement (dx, dy) / (POS_SCALE * k) for moving effects, with a
    direct (eff_type, eff_age) skip path so exact engine durations never blur."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer(
            "age_omega",
            2.0
            * math.pi
            / torch.tensor([4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]),
            persistent=False,
        )
        self.type_emb = nn.Embedding(N_EFF_SPAWN_TYPES, d)
        self.age_mlp = mlp(18, d, d)
        self.ctx_out = nn.Linear(d, d)
        nn.init.zeros_(self.ctx_out.weight)
        nn.init.zeros_(self.ctx_out.bias)
        self.mix = mlp(d, d, 2 * d)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        self.persist = nn.Linear(d, 1)
        nn.init.zeros_(self.persist.weight)
        nn.init.constant_(self.persist.bias, 1.5)
        self.dxy = nn.Linear(d, 2)
        nn.init.zeros_(self.dxy.weight)
        nn.init.zeros_(self.dxy.bias)

    def forward(self, e, ty_s=None, age_s=None):
        e_in = e
        if ty_s is not None and age_s is not None and len(e) > 0:
            af = _eff_age_features(age_s, self.age_omega).to(e.dtype)
            ctx = F.gelu(
                self.type_emb(ty_s.long().clamp(0, N_EFF_SPAWN_TYPES - 1)).to(e.dtype)
                + self.age_mlp(af)
            )
            e_in = e + self.ctx_out(ctx)
        h = e_in + self.mix(e_in)
        return self.persist(h).squeeze(-1), self.dxy(h)


class EffSpawnHead(_SpawnDecoderBase):
    """Per tubelet, predicts how many new AoE effects (circles or collinear Lurker/
    Colossus rays) appear by `f_tgt`, then decodes queries via coarse-to-fine `RoPE2D`
    cross-attention over unit rows, map cells, globals, transition actions, `f_src`
    order-queue targets (`ord_txy`), and active `f_src` precursor effects."""

    def __init__(
        self,
        d,
        heads,
        n_abilities: int,
        n_glob: int = 3,
        rope_lo: float = ROPE_SHORTEST,
    ):
        super().__init__(
            d, MAX_EFF_SPAWNS, EFF_MARGIN, n_abilities, n_glob=n_glob, rope_lo=rope_lo
        )
        self.register_buffer(
            "age_omega",
            2.0
            * math.pi
            / torch.tensor([4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]),
            persistent=False,
        )
        with torch.no_grad():
            self.count[-1].bias[0] = 2.5
        nn.init.constant_(self.real.bias, -1.5)
        self.eff_type_in = nn.Embedding(N_EFF_SPAWN_TYPES, d)
        self.eff_age_in = mlp(18, d, d)
        self.eff_kind_tag = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.eff_kind_tag, std=0.02)

        self.eff_type = nn.Linear(d, N_EFF_SPAWN_TYPES)
        self.views = nn.Linear(d, 2)
        self.n_dots = nn.Linear(d, MAX_EFF_DOTS)
        self.row_q, self.row_k = nn.Linear(d, d), nn.Linear(d, d)
        self.eff_q, self.eff_k = nn.Linear(d, d), nn.Linear(d, d)
        nn.init.zeros_(self.eff_q.weight)
        nn.init.zeros_(self.eff_q.bias)
        self.eff_ptr_bias = nn.Parameter(torch.tensor(-4.0))
        self.pos_rel = nn.Linear(d, 2)
        self.ray_dxy = nn.Linear(d, 2)
        nn.init.zeros_(self.pos_rel.weight)
        nn.init.zeros_(self.pos_rel.bias)
        nn.init.zeros_(self.ray_dxy.weight)
        nn.init.zeros_(self.ray_dxy.bias)

    def _encode_eff_mem(
        self, effs, emask, eff_txy, eff_ty, eff_age, half, dt, add_tag=True
    ):
        e_cs, e_pos = self._pos_cs_and_emb(eff_txy, half, dt)
        af = _eff_age_features(eff_age, self.age_omega).to(dt)
        em_d = emask[..., None].to(dt)
        e_mem = (
            effs.to(dt)
            + (
                e_pos
                + self.eff_type_in(eff_ty.long().clamp(0, N_EFF_SPAWN_TYPES - 1)).to(dt)
                + self.eff_age_in(af)
            )
            * em_d
        )
        if add_tag:
            e_mem = e_mem + self.eff_kind_tag.to(dt)
        return e_cs, e_mem

    def predict_count(
        self,
        glob,
        rows,
        rmask,
        half,
        acts=None,
        amask=None,
        anc_txy=None,
        aplaced=None,
        act_txy=None,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
        effs=None,
        emask=None,
        eff_txy=None,
        eff_ty=None,
        eff_age=None,
    ):
        e_mem = None
        if (
            effs is not None
            and emask is not None
            and eff_txy is not None
            and eff_ty is not None
            and eff_age is not None
            and effs.shape[2] > 0
        ):
            dt = (
                torch.get_autocast_dtype("cuda")
                if rows.is_cuda and torch.is_autocast_enabled("cuda")
                else rows.dtype
            )
            _, e_mem = self._encode_eff_mem(
                effs, emask, eff_txy, eff_ty, eff_age, half, dt, add_tag=False
            )
        return self._pool_count_ctx(
            glob,
            rows,
            rmask,
            half,
            acts=acts,
            amask=amask,
            anc_txy=anc_txy,
            aplaced=aplaced,
            act_txy=act_txy,
            ord_rows=ord_rows,
            ord_abil=ord_abil,
            ord_slot=ord_slot,
            ord_feat=ord_feat,
            omask=omask,
            ord_txy=ord_txy,
            e_mem=e_mem,
            emask=emask,
        )

    def forward(
        self,
        glob,
        rows,
        rmask,
        cells,
        anc_txy,
        cell_txy,
        half,
        acts,
        amask,
        aplaced,
        act_txy,
        n,
        ord_rows=None,
        ord_abil=None,
        ord_slot=None,
        ord_feat=None,
        omask=None,
        ord_txy=None,
        effs=None,
        emask=None,
        eff_txy=None,
        eff_ty=None,
        eff_age=None,
        need_fields=True,
        grad_ckpt=False,
    ):
        K, R, _ = rows.shape
        has_act = acts is not None and acts.shape[1] > 0
        has_ord = (
            ord_rows is not None
            and omask is not None
            and ord_txy is not None
            and ord_rows.shape[1] > 0
        )
        has_eff = (
            effs is not None
            and emask is not None
            and eff_txy is not None
            and eff_ty is not None
            and eff_age is not None
            and effs.shape[1] > 0
        )
        dt = (
            torch.get_autocast_dtype("cuda")
            if rows.is_cuda and torch.is_autocast_enabled("cuda")
            else rows.dtype
        )
        if not need_fields:
            from torch.utils.checkpoint import checkpoint

            use_ckpt = (
                grad_ckpt
                and torch.is_grad_enabled()
                and any(p.requires_grad for p in self.parameters())
            )
            chunk = 256
            reals = []
            for s in range(0, K, chunk):
                e = min(K, s + chunk)
                sl = slice(s, e)

                def _step_real(g_, r_, c_, ac_, or_, ef_, _sl=sl):
                    e_cs_c, e_mem_c = (
                        self._encode_eff_mem(
                            ef_,
                            emask[_sl],
                            eff_txy[_sl],
                            eff_ty[_sl],
                            eff_age[_sl],
                            half[_sl],
                            dt,
                            add_tag=True,
                        )
                        if has_eff
                        else (None, None)
                    )
                    x_c = self._run_decoder(
                        g_,
                        r_,
                        rmask[_sl],
                        c_,
                        anc_txy[_sl],
                        cell_txy[_sl],
                        half[_sl],
                        ac_ if has_act else None,
                        amask[_sl] if has_act else None,
                        aplaced[_sl] if has_act else None,
                        act_txy[_sl] if has_act else None,
                        n,
                        ord_rows=or_ if has_ord else None,
                        ord_abil=ord_abil[_sl] if has_ord else None,
                        ord_slot=ord_slot[_sl] if has_ord else None,
                        ord_feat=ord_feat[_sl] if has_ord else None,
                        omask=omask[_sl] if has_ord else None,
                        ord_txy=ord_txy[_sl] if has_ord else None,
                        extra_mem=e_mem_c,
                        extra_mask=emask[_sl] if has_eff else None,
                        extra_cs=e_cs_c,
                        extra_txy=eff_txy[_sl] if has_eff else None,
                    )[0]
                    return self.real(x_c).squeeze(-1)

                ac_arg = acts[sl] if has_act else rows[sl, :0, :0]
                or_arg = ord_rows[sl] if has_ord else rows[sl, :0, :0]
                ef_arg = effs[sl] if has_eff else rows[sl, :0, :0]
                if use_ckpt:
                    reals.append(
                        checkpoint(
                            _step_real,
                            glob[sl],
                            rows[sl],
                            cells[sl],
                            ac_arg,
                            or_arg,
                            ef_arg,
                            use_reentrant=False,
                        )
                    )
                else:
                    reals.append(
                        _step_real(glob[sl], rows[sl], cells[sl], ac_arg, or_arg, ef_arg)
                    )
            return None, torch.cat(reals, dim=0), None, None, None, None, None, None, None

        e_cs, e_mem = (
            self._encode_eff_mem(
                effs, emask, eff_txy, eff_ty, eff_age, half, dt, add_tag=True
            )
            if has_eff
            else (None, None)
        )
        (
            x,
            pos_0_txy,
            q_cs,
            r_mem,
            r_cs,
            c_mem,
            c_cs,
            a_mem,
            a_cs,
            o_mem,
            o_cs,
        ) = self._run_decoder(
            glob,
            rows,
            rmask,
            cells,
            anc_txy,
            cell_txy,
            half,
            acts,
            amask,
            aplaced,
            act_txy,
            n,
            ord_rows=ord_rows,
            ord_abil=ord_abil,
            ord_slot=ord_slot,
            ord_feat=ord_feat,
            omask=omask,
            ord_txy=ord_txy,
            extra_mem=e_mem,
            extra_mask=emask if has_eff else None,
            extra_cs=e_cs,
            extra_txy=eff_txy if has_eff else None,
        )
        real = self.real(x).squeeze(-1)
        eff_type = self.eff_type(x)
        owner = self.owner(x)
        views = self.views(x)
        n_dots = self.n_dots(x)
        ray_dxy = self.ray_dxy(x).float()

        logit_parts = []
        txy_parts = []
        if R > 0:
            r_logits = _rope_ptr_logits(
                self.row_q, self.row_k, x, r_mem, q_cs, r_cs, self.dh_s
            ).masked_fill(~rmask[:, None], -1e4)
            logit_parts.append(r_logits)
            txy_parts.append(anc_txy.float())
        c_logits = _rope_ptr_logits(
            self.cell_q, self.cell_k, x, c_mem, q_cs, c_cs, self.dh_s
        )
        logit_parts.append(c_logits)
        txy_parts.append(cell_txy.float())
        if a_mem is not None and a_mem.shape[1] > 0:
            a_logits = _rope_ptr_logits(
                self.act_q, self.act_k, x, a_mem, q_cs, a_cs, self.dh_s
            ).masked_fill(~aplaced[:, None], -1e4)
            logit_parts.append(a_logits)
            txy_parts.append(act_txy.float())
        if o_mem is not None and o_mem.shape[1] > 0:
            o_logits = _rope_ptr_logits(
                self.ord_q, self.ord_k, x, o_mem, q_cs, o_cs, self.dh_s
            ).masked_fill(~omask[:, None], -1e4)
            logit_parts.append(o_logits)
            txy_parts.append(ord_txy.float())
        if e_mem is not None and e_mem.shape[1] > 0:
            e_logits = (
                _rope_ptr_logits(self.eff_q, self.eff_k, x, e_mem, q_cs, e_cs, self.dh_s)
                + self.eff_ptr_bias.float()
            ).masked_fill(~emask[:, None], -1e4)
            logit_parts.append(e_logits)
            txy_parts.append(eff_txy.float())
        w_rca = F.softmax(torch.cat(logit_parts, dim=-1), dim=-1)
        rca_txy = torch.cat(txy_parts, dim=1)
        start_pos = torch.einsum("kqm,kmp->kqp", w_rca, rca_txy) + self.pos_rel(x).float()
        return x, real, start_pos, pos_0_txy, ray_dxy, eff_type, owner, views, n_dots


class RecipientHead(nn.Module):
    """Scores each live owned unit row at anchor frame f_anc as a recipient of action
    (ub, uf, sl), combining content matching, placed RoPE2D spatial proximity, and
    action-gated routing over f_anc's control/selection groups plus causal intra-tubelet
    box/click selections."""

    def __init__(self, d, rope_lo: float = ROPE_SHORTEST):
        super().__init__()
        dh_s = max(4, ((d // 2) // 4) * 4)
        dh_c = d - dh_s
        self.dh_c, self.dh_s = dh_c, dh_s
        self.q_mix = mlp(d, d)
        self.k_mix = mlp(d, d)
        self.qc = nn.Linear(d, dh_c, bias=False)
        self.kc = nn.Linear(d, dh_c, bias=False)
        self.qs = nn.Linear(d, dh_s, bias=False)
        self.ks = nn.Linear(d, dh_s, bias=False)
        self.rope = RoPE2D(dh_s, lo=rope_lo, hi=256.0)
        self.sel_gate = mlp(d, C_GROUPS + 2)
        self.row_bias = nn.Linear(d, 1)
        self.cmd_bias = nn.Linear(d, 1)
        nn.init.zeros_(self.cmd_bias.weight)
        nn.init.constant_(self.cmd_bias.bias, -2.0)

    def forward(self, q_tok, k_tok, xy_a, placed, xy_r, grp_feat):
        qm = self.q_mix(q_tok)
        km = self.k_mix(k_tok)
        qc, kc = self.qc(qm), self.kc(km)
        score_c = torch.einsum("ud,urd->ur", qc, kc).float() / math.sqrt(self.dh_c)
        qs = self.qs(qm)[:, None, None]
        ks = self.ks(km)[:, None]
        qs = self.rope.rotate(qs, self.rope.angles(xy_a[:, None])).squeeze(2).squeeze(1)
        ks = self.rope.rotate(ks, self.rope.angles(xy_r)).squeeze(1)
        score_s = (
            torch.einsum("ud,urd->ur", qs, ks).float() / math.sqrt(self.dh_s)
        ) * placed[:, None]
        gate = self.sel_gate(qm).float()
        score_g = torch.einsum("uc,urc->ur", gate, grp_feat.float())
        return (
            score_c
            + score_s
            + score_g
            + self.row_bias(km).squeeze(-1).float()
            + self.cmd_bias(qm).float()
        )
