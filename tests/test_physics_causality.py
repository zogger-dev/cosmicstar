"""The one-pass model's dependencies on a real window, exactly: a frame's clean state
holds no action of that frame and nothing later."""

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cosmicstar.worldmodel import l0_physics as physics  # noqa: E402
from cosmicstar.worldmodel.core import Vocab, paths  # noqa: E402
from cosmicstar.worldmodel.data import (  # noqa: E402
    ActionVocab,
    EXCLUDED,
    Games,
    game_store as physics_data,
)

L = 16
SETS = ("ord", "rally", "upg")  # the trunk's order, rally and upgrade token outputs
MOVE = 16  # raw ability id of move/Move: a point-targeted order


def load(tubelet=4):
    vocab, avocab = (
        Vocab.load(paths.VOCAB_PATH),
        ActionVocab(),
    )
    ids = {
        os.path.basename(p)[: -len(".index.npz")]
        for p in glob.glob("data/games_v3/1v1/*/*/*.index.npz")
    }  # any game will do: nothing is learned here
    bases = physics_data.base_paths("data/games_v3", ids - set(EXCLUDED))
    games = Games(bases, vocab, avocab)
    b = None
    lo = 2 * tubelet - 1 if tubelet > 1 else 2
    hi = L - tubelet - 1 if tubelet > 1 else L - 2
    for gid in sorted(bases)[:40]:
        g = games.get(gid)
        for t0 in range(600, g.F - L - 1, 40):
            w = games.read(gid, t0, L, False)
            c = physics_data.collate([w], vocab)
            f = c["act_mask"][0].any(1).nonzero().flatten()
            f = f[(f >= lo) & (f <= hi)]
            if len(f) and (c["act_target"][0, f[0]] >= 0).any():
                b = c, int(f[0])
                break
        if b:
            break
    dh = 128 if tubelet > 1 else 32
    ff = 1024 if tubelet > 1 else 512
    return (
        physics.Physics(
            vocab,
            avocab,
            128,
            moving_neutrals=physics_data.MOVING_NEUTRALS,
            blocks=3,
            tubelet=tubelet,
            dh=dh,
            ff=ff,
        ).eval(),
        *b,
    )


def set_diff(a, c):
    """[B, steps] largest change of the order, rally and upgrade tokens that are real
    in both a and c (sets padded to different sizes compare their common places)."""
    out = []
    for k in SETS:
        n = min(a[k].shape[2], c[k].shape[2])
        if n:
            both = a[f"{k}_valid"][:, :, :n] & c[f"{k}_valid"][:, :, :n]
            out.append(((a[k][:, :, :n] - c[k][:, :, :n]).abs().amax(-1) * both).amax(2))
    return out


def diff(a, c):
    """Largest change per step/frame across rows, cells, globals and the real order,
    rally and upgrade tokens."""
    return torch.stack(
        [(a[k] - c[k]).flatten(2).abs().amax(2) for k in ("ent", "cells", "glob")]
        + set_diff(a, c)
    ).amax(0)[0]


def add_orders(c, vocab, at, slot, raw=MOVE, dxy=(0.0, 0.0), progress=0.0):
    """Appends point-targeted orders at flat places at = f * R + r (batch of one) to
    every order field the loader gives: the heads' vocab index, slot and features, and
    the trunk's raw id, slot (capped at 8), work left, target flag and place (the
    issuer's place plus dxy, in map units)."""
    R = c["mask"].shape[2]
    at = torch.as_tensor(at, dtype=torch.long)
    n = len(at)
    f, r = at // R, at % R
    sl = torch.full((n,), slot, dtype=torch.long)
    xy = torch.stack([c["x"][0, f, r], c["y"][0, f, r]], -1) + torch.tensor(dxy)
    rel = torch.tensor(dxy) / c["half"][0]
    new = dict(
        ord_at=at,
        ord_abil=torch.from_numpy(vocab.ability_index(np.full(n, raw)).astype(np.int64)),
        ord_slot=sl.clamp(max=physics_data.QUEUE - 1),
        ord_in_q=sl < physics_data.QUEUE,
        ord_trow=torch.full((n,), -1, dtype=torch.long),
        ord_feat=torch.cat([rel, torch.tensor([0.0, progress])])[None].repeat(n, 1),
        ord_abil_raw=torch.full((n,), raw, dtype=torch.long),
        ord_slot9=sl.clamp(max=physics_data.ORD_SLOTS - 1),
        ord_left=torch.full((n,), 1.0 - progress),
        ord_has_tgt=torch.zeros(n, dtype=torch.bool),
        ord_xy=xy.float(),
    )
    for k_, v in new.items():
        c[k_] = torch.cat([c[k_], v.to(c[k_].dtype)])


@torch.no_grad()
def check_mode(tubelet):
    torch.manual_seed(0)
    vocab = Vocab.load(paths.VOCAB_PATH)
    model, b, t = load(tubelet=tubelet)
    enc = model.enc
    k = max(1, tubelet)
    for blk in enc.modules():
        if isinstance(blk, physics.Block):
            torch.nn.init.normal_(
                blk.act.o.weight, std=0.02
            )  # it starts at zero, the identity: actions would show no effect at all
            torch.nn.init.normal_(blk.bias, std=0.5)
            torch.nn.init.normal_(blk.space_bias, std=0.5)
    clean, upd = enc(b)
    print(
        f"[tubelet={k}] frames",
        L,
        "action frame",
        t,
        "rows",
        b["mask"].shape[2],
        "grid",
        b["grid"].shape[2:4],
        "finite",
        all(torch.isfinite(v).all() for v in (*clean.values(), *upd.values())),
        flush=True,
    )
    tol = 1e-5

    # Action at frame t belongs to transition chunk m_a = (t - (k - 1)) // k:
    # clean[0 .. m_a] unchanged, upd[< m_a] unchanged, upd[m_a] changed,
    # and clean[m_a + 1] changed.
    m_a = (t - (k - 1)) // k
    c = {k_: v.clone() for k_, v in b.items()}
    m = c["act_mask"][0, t]
    c["act_num"][0, t][m] += 1.0
    c["act_target"][0, t][m & (c["act_target"][0, t] >= 0)] = 0
    a, u = enc(c)
    dc, du = diff(clean, a), diff(upd, u)
    print(
        "change an action   clean",
        [f"{x:.0e}" for x in dc.tolist()],
        "\n                 updated",
        [f"{x:.0e}" for x in du.tolist()],
        flush=True,
    )
    assert (
        dc[: m_a + 1].max() < tol
        and du[:m_a].max() < tol
        and du[m_a].item() > tol
        and dc[m_a + 1].item() > tol
    )

    # A selection at t pointing at a unit it adds: same causal boundary m_a
    c = {k_: v.clone() for k_, v in b.items()}
    slot = int(c["act_mask"][0, t].nonzero()[0, 0])
    f_anc = m_a * k + (k - 1)
    row = int(c["mask"][0, f_anc].nonzero()[-1, 0])
    c["act_sel"] = torch.tensor([[t, slot, row]])
    a, u = enc(c)
    dc, du = diff(clean, a), diff(upd, u)
    print(
        "change a selection clean",
        [f"{x:.0e}" for x in dc.tolist()],
        "\n                 updated",
        [f"{x:.0e}" for x in du.tolist()],
        flush=True,
    )
    assert (
        dc[: m_a + 1].max() < tol
        and du[:m_a].max() < tol
        and du[m_a].item() > tol
    )

    # Intra-tubelet action token causality & cross-player action isolation:
    # 1) A late action at f_late = f_anc + (k - 1) inside tubelet m_a must NOT leak
    #    backward into earlier loops' action tokens upd["act"][:, :f_late].
    # 2) Player 1's action inside tubelet m_a must NOT leak into Player 0's action
    #    tokens upd["act"][:, f_anc : f_anc + k, :K] of the same tubelet.
    K_slots = b["act_mask"].shape[2] // 2
    if K_slots > 0:
        f_late = f_anc + (k - 1)
        c_base = {k_: v.clone() for k_, v in b.items()}
        c_base["act_mask"][0, f_anc, 0] = True
        c_base["act_player"][0, f_anc, 0] = 0
        c_base["act_kind"][0, f_anc, 0] = 1
        c_base["act_mask"][0, f_late, 0] = True
        c_base["act_player"][0, f_late, 0] = 0
        c_base["act_kind"][0, f_late, 0] = 1
        _, u_base = enc(c_base)

        if k > 1:
            c_late = {k_: v.clone() for k_, v in c_base.items()}
            c_late["act_num"][0, f_late, 0] += 5.0
            c_late["act_target"][0, f_late, 0] = row
            _, u_late = enc(c_late)
            intra_leak = (
                (u_late["act"][:, :f_late] - u_base["act"][:, :f_late])
                .abs()
                .max()
                .item()
            )
            print(f"intra-tubelet reverse act leak: {intra_leak:.0e}", flush=True)
            assert intra_leak < tol
            assert (
                (u_late["act"][:, f_late] - u_base["act"][:, f_late])
                .abs()
                .max()
                .item()
                > tol
            )

        c_p1 = {k_: v.clone() for k_, v in c_base.items()}
        c_p1["act_mask"][0, f_anc, K_slots] = True
        c_p1["act_player"][0, f_anc, K_slots] = 1
        c_p1["act_kind"][0, f_anc, K_slots] = 1
        c_p1["act_num"][0, f_anc, K_slots] += 5.0
        c_p1["act_target"][0, f_anc, K_slots] = row
        _, u_p1 = enc(c_p1)
        opp_leak = (
            (
                u_p1["act"][:, f_anc : f_anc + k, :K_slots]
                - u_base["act"][:, f_anc : f_anc + k, :K_slots]
            )
            .abs()
            .max()
            .item()
        )
        print(f"cross-player simultaneous act leak: {opp_leak:.0e}", flush=True)
        assert opp_leak < tol

    # Macro-count isolation: perturbing food_cap..larva_count (incl. warp_gate_count)
    # and supply_left across all frames must change NOTHING in GlobalEncoder / trunk.
    c_macro = {k_: v.clone() for k_, v in b.items()}
    c_macro["ply_num"][:, :, :, (2, 3, 4, 5, 6, 7, 8, 9, 13)] += 100.0
    am, um = enc(c_macro)
    macro_leak = max(diff(clean, am).max().item(), diff(upd, um).max().item())
    print(f"macro-count input leak: {macro_leak:.0e}", flush=True)
    assert macro_leak == 0.0

    # Anchor-frame persistent state perturbations inside tubelet m_s:
    # nothing in earlier tubelets (< m_s) changes; tubelet m_s changes.
    t_anc = (t // k) * k + (k - 1)
    m_s = t_anc // k
    live_rows = b["mask"][0, t_anc].nonzero().flatten()
    r0, r1 = int(live_rows[0]), int(live_rows[-1])
    all_changes = dict(
        row=lambda c: c["num"][0, t_anc].__iadd__(1.0),
        ptr=lambda c: c["engaged_row"][0, t_anc, r0].fill_(r1),
        map=lambda c: c["grid"][0, t_anc].__ixor__(
            torch.tensor(1, dtype=c["grid"].dtype)
        ),
        player=lambda c: c["ply_num"][0, t_anc, :, :2].__iadd__(1.0),
    )
    # order, rally and upgrade tokens at the anchor frame (batch of one: frame = at // R)
    R_ = b["mask"].shape[2]
    sets = dict(
        order=(b["ord_at"] // R_ == t_anc, "ord_abil_raw", 1),
        rally=(b["rally_at"] // R_ == t_anc, "rally_xy", 3),
        upgrade=(b["upg_at"] == t_anc, "upg_id", 1),
    )
    for name, (sel, col, dv) in sets.items():
        if sel.any():
            all_changes[name] = lambda c, sel=sel, col=col, dv=dv: c[col].__setitem__(
                sel, c[col][sel] + dv
            )
        else:
            print(f"no {name} tokens at the anchor frame, not checked", flush=True)
    for name in all_changes:
        c = {k_: v.clone() for k_, v in b.items()}
        all_changes[name](c)
        a, u = enc(c)
        dc, du = diff(clean, a), diff(upd, u)
        print(
            f"change {name:6s} clean",
            [f"{x:.0e}" for x in dc.tolist()],
            flush=True,
        )
        assert (
            (m_s == 0 or (dc[:m_s].max() < tol and du[:m_s].max() < tol))
            and dc[m_s].item() > tol
        )

    # A padded/absent row slot at t_anc changes nothing real
    if (~b["mask"][0, t_anc]).any():
        c = {k_: v.clone() for k_, v in b.items()}
        r = (~b["mask"][0, t_anc]).nonzero()[0, 0]
        c["x"][0, t_anc, r] += 5
        c["num"][0, t_anc, r] += 5
        c["engaged_row"][0, t_anc, r] = r0
        c["parent_row"][0, t_anc, r] = r0
        c["addon_row"][0, t_anc, r] = r0
        a, u = enc(c)
        real = {k_: (clean[k_], a[k_]) for k_ in ("cells", "glob")}
        change = max((p - n).abs().max() for p, n in real.values())
        kf_idx = (
            torch.arange(L // k) * k + (k - 1) if k > 1 else torch.arange(L)
        )
        valid_m = b["mask"][:, kf_idx]
        change = max(
            change,
            ((clean["ent"] - a["ent"]).abs().amax(-1) * valid_m).max(),
            *(x.max() for x in set_diff(clean, a)),
        )
        print("change an absent row, others", f"{change:.0e}", flush=True)
        assert change < tol

    # abilities and buffs of an absent row: (unit, item) pairs that are masked out. A
    # live row is masked here, since a window can have every row present at its anchors
    c0 = {k_: v.clone() for k_, v in b.items()}
    r = int(b["mask"][0, t_anc].nonzero()[-1, 0])
    c0["mask"][0, t_anc, r] = c0["alive"][0, t_anc, r] = False
    a0, u0 = enc(c0)
    c = {k_: v.clone() for k_, v in c0.items()}
    at_r = torch.tensor([t_anc * R_ + r] * 2)
    c["ab_at"] = torch.cat([c["ab_at"], at_r])
    c["ab_id"] = torch.cat([c["ab_id"], torch.tensor([MOVE, 23])])
    c["buff_at"] = torch.cat([c["buff_at"], at_r[:1]])
    c["buff_id"] = torch.cat([c["buff_id"], torch.tensor([5])])
    a, u = enc(c)
    pair_leak = max(diff(a0, a).max().item(), diff(u0, u).max().item())
    print(f"pairs of an absent row: {pair_leak:.0e}", flush=True)
    assert pair_leak < tol

    # empty available-ability and buff sets: finite outputs, no NaN from the pools
    c = {k_: v.clone() for k_, v in b.items()}
    for k_ in ("ab_at", "ab_id", "buff_at", "buff_id"):
        c[k_] = c[k_][:0]
    a, u = enc(c)
    assert all(torch.isfinite(v).all() for v in (*a.values(), *u.values()))
    print("empty ability and buff sets: finite", flush=True)

    # order, rally and upgrade tokens added at the last anchor reach none of the
    # earlier steps. More orders than any frame has grows the order set, so every
    # earlier frame also gets more padded order tokens, which must change nothing (the
    # longer sequence changes summation order: float noise near 1e-6, under tol)
    m_l = L // k - 1
    f_l = m_l * k + (k - 1)
    live_l = b["mask"][0, f_l].nonzero().flatten()
    r_l = int(live_l[0])
    n_add = clean["ord"].shape[2] + 1
    c = {k_: v.clone() for k_, v in b.items()}
    add_orders(c, vocab, [f_l * R_ + r_l] * n_add, slot=0, dxy=(2.0, 1.0))
    c["ord_slot9"][-n_add:] = torch.arange(n_add).clamp(max=physics_data.ORD_SLOTS - 1)
    for k_, v in (
        ("rally_at", f_l * R_ + r_l),
        ("rally_slot", 0),
        ("rally_trow", int(live_l[-1])),
        ("upg_at", f_l),
        ("upg_player", 0),
        ("upg_id", 1),
    ):
        c[k_] = torch.cat([c[k_], torch.tensor([v], dtype=c[k_].dtype)])
    c["rally_xy"] = torch.cat([c["rally_xy"], c["ord_xy"][-1:] + 4.0])
    a, u = enc(c)
    assert a["ord"].shape[2] > clean["ord"].shape[2]  # the set grew: more padding
    dc, du = diff(clean, a), diff(upd, u)
    print(
        "add tokens at the last anchor clean",
        [f"{x:.0e}" for x in dc.tolist()],
        flush=True,
    )
    assert dc[:m_l].max() < tol and du[:m_l].max() < tol and dc[m_l].item() > tol

    # Non-anchor sub-frame invariance & effect tubelet causality when k > 1
    if k > 1:
        t_sub = (t // k) * k + 1  # non-anchor sub-frame (anchor is + 3)
        c_sub = {k_: v.clone() for k_, v in b.items()}
        c_sub["x"][0, t_sub] += 25.0
        c_sub["num"][0, t_sub] += 50.0
        c_sub["engaged_row"][0, t_sub, r0] = r1
        c_sub["grid"][0, t_sub] ^= torch.tensor(1, dtype=c_sub["grid"].dtype)
        c_sub["ply_num"][0, t_sub] += 10.0
        cs1, us1 = enc(c_sub)
        sub_leak = max(diff(clean, cs1).max().item(), diff(upd, us1).max().item())
        print(f"non-anchor state sub-frame leak: {sub_leak:.0e}", flush=True)
        assert sub_leak == 0.0

        # Effect 4->1 tubelet causality and masked-slot invariance
        m_e = t_anc // k
        f_e0 = m_e * k
        ce = {k_: v.clone() for k_, v in b.items()}
        X_e = max(2, ce["eff_mask"].shape[2] + 2)
        pad_e = lambda t_, val=0: (
            torch.nn.functional.pad(t_, (0, X_e - t_.shape[2]), value=val)
            if t_.ndim == 3
            else torch.nn.functional.pad(t_, (0, 0, 0, X_e - t_.shape[2]), value=val)
        )
        for ek, ev in (
            ("eff_mask", False),
            ("eff_type", 0),
            ("eff_owner", 2),
            ("eff_view", 0),
            ("eff_xy", 0.0),
            ("eff_radius", 0.0),
            ("eff_age", 0.0),
        ):
            if ek in ce:
                ce[ek] = pad_e(ce[ek], ev)
        ce["eff_mask"][0, f_e0 : f_e0 + k, X_e - 2] = True
        ce["eff_type"][0, f_e0 : f_e0 + k, X_e - 2] = 1
        ce["eff_owner"][0, f_e0 : f_e0 + k, X_e - 2] = 0
        ce["eff_view"][0, f_e0 : f_e0 + k, X_e - 2] = 0
        ce["eff_xy"][0, f_e0 : f_e0 + k, X_e - 2] = torch.tensor([3.5, -2.25])
        ce["eff_radius"][0, f_e0 : f_e0 + k, X_e - 2] = 1.5 / 8.0
        ce["eff_age"][0, f_e0 : f_e0 + k, X_e - 2] = torch.arange(k, dtype=torch.float32)
        ce["eff_mask"][0, f_e0 : f_e0 + k, X_e - 1] = False

        ec1, eu1 = enc(ce)
        dc_e, du_e = diff(clean, ec1), diff(upd, eu1)
        assert m_e == 0 or (dc_e[:m_e].max() < tol and du_e[:m_e].max() < tol)
        assert dc_e[m_e].item() > tol

        # Perturbing masked-out effect slot X_e-1 must change nothing anywhere
        ce_m = {k_: v.clone() for k_, v in ce.items()}
        ce_m["eff_xy"][0, f_e0, X_e - 1] = torch.tensor([99.0, -77.0])
        ce_m["eff_age"][0, f_e0, X_e - 1] = 123.0
        ec2, eu2 = enc(ce_m)
        eff_mask_leak = max(diff(ec1, ec2).max().item(), diff(eu1, eu2).max().item())
        if eu1["eff"].shape[2] > 0:
            eff_mask_leak = max(
                eff_mask_leak,
                (eu1["eff"] - eu2["eff"]).abs().max().item(),
            )
        print(f"masked effect slot leak: {eff_mask_leak:.0e}", flush=True)
        assert eff_mask_leak < tol

        # Perturbing active effect age/radius at m_e must not leak to earlier tubelets [:m_e]
        ce_p = {k_: v.clone() for k_, v in ce.items()}
        ce_p["eff_age"][0, f_e0 : f_e0 + k, X_e - 2] += 10.0
        ec3, eu3 = enc(ce_p)
        if m_e > 0 and eu1["eff"].shape[2] == eu3["eff"].shape[2] and eu1["eff"].shape[2] > 0:
            eff_tok_leak = (eu1["eff"][:, :m_e] - eu3["eff"][:, :m_e]).abs().max().item()
            print(f"eff token backward leak: {eff_tok_leak:.0e}", flush=True)
            assert eff_tok_leak < tol

    # Verify neutral critters never appear in births
    if len(b["birth_r"]):
        born_owners = b["owner"][b["birth_b"], b["birth_r"]]
        assert (born_owners != physics_data.NEUTRAL).all(), "neutral birth leaked!"

    with torch.enable_grad():
        # Verify detached probes flow ZERO gradient into encoder / trunk / main heads
        model.zero_grad(set_to_none=True)
        cl_g, up_g = model.enc(b)
        m_start = 1 if (k > 1 and (L // k) > 2) else 0
        m_end = (L // k - 1) if k > 1 else (L - 1)
        f_src = (
            torch.arange(m_start, m_end) * k + (k - 1)
            if k > 1
            else torch.arange(m_start, m_end)
        )
        f_tgt = f_src + k
        _, pr_ply, _ = model.player_losses(
            up_g["glob"][:, m_start:m_end, 1:3],
            cl_g["glob"][:, m_start:m_end, 1:3],
            b,
            f_src,
            f_tgt,
        )
        _, pr_pb, _ = model.map_loss(
            up_g["cells"][:, m_start:m_end],
            cl_g["cells"][:, m_start:m_end],
            b,
            f_src,
            f_tgt,
        )
        (pr_ply + pr_pb).backward()
        trunk_modules = (
            model.enc,
            model.g,
            model.head,
            model.births,
            model.eff_persist,
            model.eff_spawns,
            model.map_dec,
            model.map_src_mlp,
            model.map_stay,
            model.player_next,
            model.recip,
        )
        for mod in trunk_modules:
            for p_ in mod.parameters():
                assert p_.grad is None, "detached probe leaked gradient into trunk!"
        assert any(
            p_.grad is not None and p_.grad.abs().max() > 0
            for p_ in model.ply_probe.parameters()
        )
        assert any(
            p_.grad is not None and p_.grad.abs().max() > 0
            for p_ in model.pb_probe.parameters()
        )
        model.zero_grad(set_to_none=True)

        # Full forward + backward including a non-Larva player birth, a queued order
        # target at f_s0, a persisting GuardianShield, a spawned PsiStorm circle, and
        # a spawned 9-dot LurkerSpines collinear ray
        b_grad = {k_: v.clone() for k_, v in b.items()}
        f_s0 = int(f_src[0].item())
        f_b = int(f_tgt[0].item())
        F_tot, R_tot = b_grad["mask"].shape[1], b_grad["mask"].shape[2]

        # Verify Larva position loss is strictly 0.0 and Larva births are ignored
        f_sl = int(f_src[-1].item())
        f_tl = int(f_tgt[-1].item())
        live_sl = b_grad["mask"][0, f_sl] & b_grad["alive"][0, f_sl] & b_grad["mask"][0, f_tl]
        live_rl = live_sl.nonzero().flatten()
        live_s0 = b_grad["mask"][0, f_s0] & b_grad["alive"][0, f_s0] & b_grad["mask"][0, f_b]
        live_r0 = live_s0.nonzero().flatten()
        if len(live_rl):
            r_lv = int(live_rl[0])
            b_lv1 = {k_: v.clone() for k_, v in b_grad.items()}
            b_lv1["rtype"][0, f_sl, r_lv] = model.larva
            b_lv1["rtype"][0, f_tl, r_lv] = model.larva
            b_lv2 = {k_: v.clone() for k_, v in b_lv1.items()}
            b_lv2["x"][0, f_tl, r_lv] += 12.5
            b_lv2["y"][0, f_tl, r_lv] -= 9.25
            with torch.no_grad():
                _, logs_lv1 = model(b_lv1)
                _, logs_lv2 = model(b_lv2)
            lv_pos_leak = abs(float(logs_lv1["pos"] - logs_lv2["pos"]))
            print(f"larva pos loss leak: {lv_pos_leak:.0e}", flush=True)
            assert lv_pos_leak == 0.0, f"larva position loss was not zeroed: {lv_pos_leak}"

            # Adding a synthetic Larva birth must not change birth_count loss
            b_lvb = {k_: v.clone() for k_, v in b_lv1.items()}
            b_lvb["birth_count"][0, f_tl - 1] += 1
            b_lvb["birth_b"] = torch.cat([b_lvb["birth_b"], torch.tensor([0])])
            b_lvb["birth_f"] = torch.cat([b_lvb["birth_f"], torch.tensor([f_tl])])
            b_lvb["birth_r"] = torch.cat([b_lvb["birth_r"], torch.tensor([r_lv])])
            b_lvb["birth_p"] = torch.cat([b_lvb["birth_p"], torch.tensor([-1])])
            with torch.no_grad():
                _, logs_lvb = model(b_lvb)
            lv_birth_leak = abs(float(logs_lv1["birth_count"] - logs_lvb["birth_count"]))
            print(f"larva birth loss leak: {lv_birth_leak:.0e}", flush=True)
            assert lv_birth_leak == 0.0, f"larva birth was not excluded: {lv_birth_leak}"

        # Verify order-queue causality: non-anchor frame orders & future tubelet orders never leak
        if len(f_src) >= 2 and len(live_r0):
            r_ord = int(live_r0[0])
            f_slast = int(f_src[-1].item())
            b_oc1 = {k_: v.clone() for k_, v in b_grad.items()}
            b_oc2 = {k_: v.clone() for k_, v in b_grad.items()}
            # Inject an order at a future anchor frame f_slast (and if k > 1, a non-anchor frame f_s0 - 1)
            extra_at = [f_slast * R_tot + r_ord]
            if k > 1 and f_s0 > 0:
                extra_at.append((f_s0 - 1) * R_tot + r_ord)
            add_orders(b_oc2, vocab, extra_at, slot=1, dxy=(3.0, -2.0))
            with torch.no_grad():
                _, u_oc = model.enc(b_oc1)
                nxt_oc = {k_: v[:, m_start:m_end] for k_, v in u_oc.items() if k_ != "act"}
                rm_oc = b_oc1["mask"][:, f_src]
                ax_oc = (
                    (torch.stack([b_oc1["x"][:, f_src], b_oc1["y"][:, f_src]], -1).float() - b_oc1["center"][:, None, None].float())
                    / b_oc1["half"][:, None, None].float()
                ) * rm_oc[..., None].float()
                half_oc = b_oc1["half"][:, None].expand(1, len(f_src), 2).float()
                so1 = model._extract_src_orders(b_oc1, nxt_oc["ent"], ax_oc, rm_oc, f_src)
                so2 = model._extract_src_orders(b_oc2, nxt_oc["ent"], ax_oc, rm_oc, f_src)
                bc1 = model.births.predict_count(
                    nxt_oc["glob"], nxt_oc["ent"], rm_oc, half_oc, anc_txy=ax_oc,
                    ord_rows=so1[0], ord_abil=so1[1], ord_slot=so1[2], ord_feat=so1[3], omask=so1[4], ord_txy=so1[5],
                )
                bc2 = model.births.predict_count(
                    nxt_oc["glob"], nxt_oc["ent"], rm_oc, half_oc, anc_txy=ax_oc,
                    ord_rows=so2[0], ord_abil=so2[1], ord_slot=so2[2], ord_feat=so2[3], omask=so2[4], ord_txy=so2[5],
                )
                ord_bwd_leak = (bc1[:, :-1] - bc2[:, :-1]).abs().max().item()
                print(f"ord token backward/non-anchor leak: {ord_bwd_leak:.0e}", flush=True)
                assert ord_bwd_leak < tol

        p_rows = (
            (b_grad["owner"][0] != physics_data.NEUTRAL)
            & b_grad["mask"][0, f_b]
            & (b_grad["rtype"][0, f_b] != model.larva)
        ).nonzero().flatten()
        if len(p_rows):
            r_b = int(p_rows[0])
            b_grad["birth_count"][0, f_b - 1] += 1
            b_grad["birth_b"] = torch.cat([b_grad["birth_b"], torch.tensor([0])])
            b_grad["birth_f"] = torch.cat([b_grad["birth_f"], torch.tensor([f_b])])
            b_grad["birth_r"] = torch.cat([b_grad["birth_r"], torch.tensor([r_b])])
            b_grad["birth_p"] = torch.cat([b_grad["birth_p"], torch.tensor([-1])])

        # Inject a queued point-targeted order (slot=1) on a live unit at f_s0
        if len(live_r0):
            r_q = int(live_r0[0])
            add_orders(b_grad, vocab, [f_s0 * R_tot + r_q], slot=1, dxy=(-2.0, 3.0))

        X_add = 12
        pad_eg = lambda t_, val=0: (
            torch.nn.functional.pad(t_, (0, X_add), value=val)
            if t_.ndim == 3
            else torch.nn.functional.pad(t_, (0, 0, 0, X_add), value=val)
        )
        x0_i = b_grad["eff_mask"].shape[2]
        for ek, ev in (
            ("eff_mask", False),
            ("eff_type", 0),
            ("eff_owner", 2),
            ("eff_view", 0),
            ("eff_xy", 0.0),
            ("eff_radius", 0.0),
            ("eff_age", 0.0),
        ):
            if ek in b_grad:
                b_grad[ek] = pad_eg(b_grad[ek], ev)
        # Persisting GuardianShield (id=2) from f_s0 (age=5) -> f_b (age=5+k)
        b_grad["eff_mask"][0, f_s0, x0_i] = True
        b_grad["eff_type"][0, f_s0, x0_i] = 2
        b_grad["eff_owner"][0, f_s0, x0_i] = 0
        b_grad["eff_xy"][0, f_s0, x0_i] = torch.tensor([2.0, 3.0])
        b_grad["eff_radius"][0, f_s0, x0_i] = 4.0 / 8.0
        b_grad["eff_age"][0, f_s0, x0_i] = 5.0

        b_grad["eff_mask"][0, f_b, x0_i] = True
        b_grad["eff_type"][0, f_b, x0_i] = 2
        b_grad["eff_owner"][0, f_b, x0_i] = 0
        b_grad["eff_xy"][0, f_b, x0_i] = torch.tensor([2.3, 3.1])
        b_grad["eff_radius"][0, f_b, x0_i] = 4.0 / 8.0
        b_grad["eff_age"][0, f_b, x0_i] = float(5 + k)

        # Spawned PsiStorm circle (id=1, age=0) at f_b
        b_grad["eff_mask"][0, f_b, x0_i + 1] = True
        b_grad["eff_type"][0, f_b, x0_i + 1] = 1
        b_grad["eff_owner"][0, f_b, x0_i + 1] = 1
        b_grad["eff_xy"][0, f_b, x0_i + 1] = torch.tensor([-4.0, 1.5])
        b_grad["eff_radius"][0, f_b, x0_i + 1] = 1.5 / 8.0
        b_grad["eff_age"][0, f_b, x0_i + 1] = 0.0

        # Spawned 9-dot LurkerSpines ray (id=12, step=1.0, age=0) at f_b
        for d_i in range(9):
            sl_e = x0_i + 2 + d_i
            b_grad["eff_mask"][0, f_b, sl_e] = True
            b_grad["eff_type"][0, f_b, sl_e] = 12
            b_grad["eff_owner"][0, f_b, sl_e] = 0
            b_grad["eff_xy"][0, f_b, sl_e] = torch.tensor([float(d_i), 0.0])
            b_grad["eff_radius"][0, f_b, sl_e] = 0.5 / 8.0
            b_grad["eff_age"][0, f_b, sl_e] = 0.0

        loss, logs = model(b_grad)
        assert torch.isfinite(loss), f"non-finite loss: {logs}"
        loss.backward()
        for name_m, mod_m in (
            ("eff_persist", model.eff_persist),
            ("eff_spawns", model.eff_spawns),
            ("map_src_mlp", model.map_src_mlp),
            ("map_stay", model.map_stay),
            ("stay_type", model.head.stay_type),
            ("births.cnt_pool", model.births.cnt_pool),
            ("births.anc_q", model.births.anc_q),
            ("births.ord_q", model.births.ord_q),
            ("births.ord_feat_in", model.births.ord_feat_in),
            ("eff_spawns.cnt_pool", model.eff_spawns.cnt_pool),
            ("eff_spawns.anc_q", model.eff_spawns.anc_q),
            ("eff_spawns.ord_q", model.eff_spawns.ord_q),
            ("eff_spawns.ord_feat_in", model.eff_spawns.ord_feat_in),
            ("eff_spawns.eff_q", model.eff_spawns.eff_q),
            ("eff_spawns.eff_type_in", model.eff_spawns.eff_type_in),
        ):
            assert any(
                p_.grad is not None and p_.grad.abs().max() > 0
                for p_ in mod_m.parameters()
            ), f"{name_m} got zero gradient!"
        model.zero_grad(set_to_none=True)


def main():
    check_mode(tubelet=4)
    check_mode(tubelet=1)
    print("no leaks")


if __name__ == "__main__":
    main()
