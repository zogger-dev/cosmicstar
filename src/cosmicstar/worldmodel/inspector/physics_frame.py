"""Per-frame `L0` `Physics` forward pass, counterfactual sandbox, and 2D map payload."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch

from ..data.game_store import Game, I, NEUTRAL, collate


class PhysicsFrameMixin:
    """Single-frame `L0` `Physics` inspection, counterfactual edits, and terrain/fog extraction."""

    def inspect_frame(
        self,
        gid: str,
        loop_t: int,
        window_len: int = 8,
        counterfactual: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Runs a causal `L0` `Physics` forward pass ending at game loop `loop_t`."""
        with self.lock:
            t_start = time.time()
            g = self._get_game(gid)
            meta_info = self.catalog_by_id.get(gid, {"gid": gid, "duration_loops": g.F})

            k = max(1, int(self.model.enc.tubelet))
            n_tub = max(2, min(12, int(window_len)))
            F_read = n_tub * k
            loop_t = max(F_read, min(g.F - 2, int(loop_t)))
            t0 = loop_t - (F_read - 1)
            f_curr = F_read - 1

            w = g.window(t0, F_read, swap=False)
            b_cpu = collate([w], self.vocab, drop_dense_slots=False)
            b = {
                key: (val.to(self.device, non_blocking=True) if isinstance(val, torch.Tensor) else val)
                for key, val in b_cpu.items()
            }

            if counterfactual:
                b = self._apply_counterfactual(b, f_curr, counterfactual)

            analysis = self._forward_physics_frame(
                b, f_curr, self.ruleset_names(g.ruleset)
            )
            map_payload = self._extract_map_payload(g, b, f_curr)
            hud_payload = self._extract_hud_and_production(
                g, w, b, f_curr, int(loop_t), analysis["units"], meta_info
            )

            elapsed_ms = round((time.time() - t_start) * 1000.0, 1)
            return {
                "gid": gid,
                "loop_t": int(loop_t),
                "time_s": round(loop_t / 22.4, 2),
                "window_len": n_tub,
                "elapsed_ms": elapsed_ms,
                "active_ckpt": os.path.basename(self.active_ckpt),
                "meta": meta_info,
                "map": map_payload,
                "hud": hud_payload["hud"],
                "production": hud_payload["production"],
                "forces": hud_payload["forces"],
                "units_lost": hud_payload.get("units_lost", {"p1": [], "p2": []}),
                **analysis,
            }

    def _apply_counterfactual(
        self, b: dict[str, torch.Tensor], f_curr: int, cf: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Clones batch `b` and applies counterfactual unit position/HP/deletion edits at `f_curr`."""
        b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        R = b["mask"].shape[2]
        for row_idx in cf.get("deleted_rows", []):
            r = int(row_idx)
            if 0 <= r < R:
                b["alive"][0, f_curr:, r] = False
                b["mask"][0, f_curr:, r] = False
                # its order and rally tokens are not masked with it: drop them too
                for cols in (
                    ("ord_at", "ord_abil", "ord_feat", "ord_in_q", "ord_slot",
                     "ord_trow", "ord_abil_raw", "ord_slot9", "ord_left",
                     "ord_has_tgt", "ord_xy"),
                    ("rally_at", "rally_slot", "rally_trow", "rally_xy"),
                ):
                    at = b[cols[0]]
                    keep = ~((at % R == r) & (at // R >= f_curr))
                    for col in cols:
                        b[col] = b[col][keep]

        for row_str, xy in cf.get("moved_rows", {}).items():
            r = int(row_str)
            if 0 <= r < b["x"].shape[2] and len(xy) == 2:
                dx = float(xy[0]) - float(b["x"][0, f_curr, r].item())
                dy = float(xy[1]) - float(b["y"][0, f_curr, r].item())
                b["x"][0, f_curr, r] = float(xy[0])
                b["y"][0, f_curr, r] = float(xy[1])
                if not cf.get("keep_velocity_spike", False) and f_curr > 0:
                    b["x"][0, f_curr - 1, r] = b["x"][0, f_curr - 1, r] + dx
                    b["y"][0, f_curr - 1, r] = b["y"][0, f_curr - 1, r] + dy

        for row_str, hp_mult in cf.get("hp_scale", {}).items():
            r = int(row_str)
            if 0 <= r < b["num"].shape[2]:
                mult = max(0.0, min(1.0, float(hp_mult)))
                b["num"][0, f_curr, r, I["hp"]] *= mult
                b["num"][0, f_curr, r, I["shield"]] *= mult
        return b

    def _forward_physics_frame(
        self, b: dict[str, torch.Tensor], f_curr: int, names: dict[str, Any]
    ) -> dict[str, Any]:
        """Runs `PhysicsEncoder` + next-tubelet transition head `g` on the ending tubelet.
        Token layout of a frame (or tubelet): [3 globals | R units | effects | orders |
        rallies | upgrades | map cells]."""
        dev_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        with torch.no_grad(), torch.autocast(
            device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")
        ):
            _, upd = self.model.enc(b)
            s_last = upd["ent"][:, -1:]
            p_last = s_last + self.model.g(s_last)
            ent_s = s_last[0, 0].float()  # [R, d_tube]
            ent_p = p_last[0, 0].float()  # [R, d_tube]
            glob_s = upd["glob"][0, -1].float()  # [3, d_tube]
            eff_s = upd["eff"][0, -1].float()  # [X_t, d_tube]
            set_s = {k: upd[k][0, -1].float() for k in ("ord", "rally", "upg")}

        mask = b["mask"][0, f_curr] & b["alive"][0, f_curr] & (b["inside"][0, f_curr] == 0)
        R = int(mask.shape[0])
        g0 = 3
        live_rows = torch.nonzero(mask).squeeze(-1).cpu().numpy().astype(int).tolist()
        if isinstance(live_rows, int):
            live_rows = [live_rows]

        pca_rgb_by_row: dict[int, list[int]] = {r: [160, 160, 160] for r in live_rows}
        if len(live_rows) >= 3:
            live_t = torch.as_tensor(live_rows, dtype=torch.long, device=ent_s.device)
            v_live = ent_s[live_t]
            v_cent = v_live - v_live.mean(dim=0, keepdim=True)
            try:
                _, _, vt = torch.linalg.svd(v_cent, full_matrices=False)
                proj = (v_cent @ vt[:3].t()).cpu().numpy()
                lo = np.percentile(proj, 5, axis=0, keepdims=True)
                hi = np.percentile(proj, 95, axis=0, keepdims=True)
                rgb = (
                    np.clip((proj - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0) * 215.0 + 40.0
                ).astype(int)
                for idx_i, r in enumerate(live_rows):
                    pca_rgb_by_row[r] = rgb[idx_i].tolist()
            except Exception:
                pass

        s_norms = ent_s.norm(dim=-1).cpu().numpy()
        delta_norms = (ent_p - ent_s).norm(dim=-1).cpu().numpy()

        rtype_np = b["rtype"][0, f_curr].detach().cpu().numpy().astype(int)
        x_np = b["x"][0, f_curr].detach().cpu().numpy()
        y_np = b["y"][0, f_curr].detach().cpu().numpy()
        vx_np = (
            (b["x"][0, f_curr] - b["x"][0, max(0, f_curr - 1)]).detach().cpu().numpy()
            if f_curr > 0
            else np.zeros(R, dtype=np.float32)
        )
        vy_np = (
            (b["y"][0, f_curr] - b["y"][0, max(0, f_curr - 1)]).detach().cpu().numpy()
            if f_curr > 0
            else np.zeros(R, dtype=np.float32)
        )
        num_np = b["num"][0, f_curr].detach().cpu().numpy()
        abil_names = names["abilities"]
        ord_at = b["ord_at"].cpu().numpy()
        ord_raw = b["ord_abil_raw"].cpu().numpy()
        ord_slot = b["ord_slot9"].cpu().numpy()
        ord_xy = b["ord_xy"].cpu().numpy()
        now = np.nonzero(ord_at // R == f_curr)[0]  # B = 1: flat (f, r) is f * R + r
        cur_abil = {
            int(ord_at[i] % R): int(ord_raw[i]) for i in now if ord_slot[i] == 0
        }  # each row's current order (raw id)
        raw_own_np = b["owner"][0].detach().cpu().numpy().astype(int)
        center_xy = b["center"][0].detach().cpu().numpy()
        cx, cy = float(center_xy[0]), float(center_xy[1])

        units_out = []
        for r in live_rows:
            tok_i = g0 + r
            utype = int(rtype_np[r])
            raw_own = int(raw_own_np[r])
            own = 0 if raw_own == NEUTRAL else raw_own + 1
            um = self.unit_meta.get(
                utype,
                {
                    "name": f"Unit_{utype}",
                    "category": "other",
                    "structure": False,
                    "worker": False,
                    "flying": False,
                    "minerals": 0,
                    "vespene": 0,
                    "food": 0.0,
                },
            )
            a_id = cur_abil.get(r, 0)
            units_out.append(
                {
                    "row": r,
                    "tok_idx": tok_i,
                    "owner": own,
                    "rtype": utype,
                    "name": um["name"],
                    "category": um["category"],
                    "structure": um["structure"],
                    "worker": um["worker"],
                    "flying": bool(um.get("flying", False)),
                    "value": int(um["minerals"] + um["vespene"]),
                    "x": round(float(x_np[r]), 2),
                    "y": round(float(y_np[r]), 2),
                    "vx": round(float(vx_np[r]), 3),
                    "vy": round(float(vy_np[r]), 3),
                    "emb_norm": round(float(s_norms[r]), 3),
                    "pred_delta": round(float(delta_norms[r]), 3),
                    "hp": round(float(num_np[r, I["hp"]]), 1),
                    "hp_max": round(float(num_np[r, I["hp_max"]]), 1),
                    "shield": round(float(num_np[r, I["shield"]]), 1),
                    "shield_max": round(float(num_np[r, I["shield_max"]]), 1),
                    "energy": round(float(num_np[r, I["energy"]]), 1),
                    "contents": round(float(num_np[r, I["contents"]]), 0),
                    "radius": round(max(0.35, float(num_np[r, I["radius"]])), 2),
                    "facing": round(float(num_np[r, I["facing"]]), 2),
                    "weapon_cd": round(float(num_np[r, I["weapon_cooldown"]]), 1),
                    "order_abil": abil_names.get(a_id, f"Abil_{a_id}"),
                    "pca_rgb": pca_rgb_by_row[r],
                }
            )

        tokens_out = [
            {"tok_idx": 0, "kind": "global", "label": "[CLS]", "x": round(cx, 1), "y": round(cy, 1), "owner": 0},
            {"tok_idx": 1, "kind": "global", "label": "[P1]", "x": round(cx, 1), "y": round(cy, 1), "owner": 1},
            {"tok_idx": 2, "kind": "global", "label": "[P2]", "x": round(cx, 1), "y": round(cy, 1), "owner": 2},
        ]
        active_tok_ids = [0, 1, 2]
        active_vecs = [glob_s[0], glob_s[1], glob_s[2]]

        for u in units_out:
            active_tok_ids.append(u["tok_idx"])
            active_vecs.append(ent_s[u["row"]])
            tokens_out.append(
                {
                    "tok_idx": u["tok_idx"],
                    "kind": "unit",
                    "row": u["row"],
                    "label": f"{u['name']} #{u['row']}",
                    "x": u["x"],
                    "y": u["y"],
                    "owner": u["owner"],
                }
            )

        eff_mask = b["eff_mask"][0, f_curr]
        eff_xy = b["eff_xy"][0, f_curr].detach().cpu().numpy()
        eff_live = torch.nonzero(eff_mask).squeeze(-1).cpu().numpy().astype(int).tolist()
        if isinstance(eff_live, int):
            eff_live = [eff_live]
        T_t = g0 + R
        for e_i in eff_live:
            if e_i < eff_s.shape[0]:
                tok_i = T_t + e_i
                active_tok_ids.append(tok_i)
                active_vecs.append(eff_s[e_i])
                tokens_out.append(
                    {
                        "tok_idx": tok_i,
                        "kind": "effect",
                        "label": f"Effect #{e_i}",
                        "x": round(float(eff_xy[e_i, 0]), 2),
                        "y": round(float(eff_xy[e_i, 1]), 2),
                        "owner": 0,
                    }
                )

        # order, rally and upgrade tokens: a frame's items in list order are its set's
        # places (trunk._set_slots)
        own_of = lambda r: 0 if int(raw_own_np[r]) == NEUTRAL else int(raw_own_np[r]) + 1
        rly_at = b["rally_at"].cpu().numpy()
        rly_now = np.nonzero(rly_at // R == f_curr)[0]
        rly_slot, rly_xy = b["rally_slot"].cpu().numpy(), b["rally_xy"].cpu().numpy()
        upg_now = np.nonzero(b["upg_at"].cpu().numpy() == f_curr)[0]
        upg_id, upg_ply = b["upg_id"].cpu().numpy(), b["upg_player"].cpu().numpy()
        items = dict(
            ord=[
                (
                    "order",
                    f"{abil_names.get(int(ord_raw[i]), f'Abil_{int(ord_raw[i])}')}"
                    f" s{int(ord_slot[i])} of #{int(ord_at[i] % R)}",
                    ord_xy[i],
                    own_of(int(ord_at[i] % R)),
                )
                for i in now
            ],
            rally=[
                (
                    "rally",
                    f"Rally s{int(rly_slot[i])} of #{int(rly_at[i] % R)}",
                    rly_xy[i],
                    own_of(int(rly_at[i] % R)),
                )
                for i in rly_now
            ],
            upg=[
                (
                    "upgrade",
                    names["upgrades"].get(int(upg_id[i]), f"Upgrade_{int(upg_id[i])}"),
                    (cx, cy),
                    int(upg_ply[i]) + 1,
                )
                for i in upg_now
            ],
        )
        tok_i = T_t + eff_s.shape[0]
        for key in ("ord", "rally", "upg"):
            for j, (kind, label, xy, owner) in enumerate(items[key]):
                active_tok_ids.append(tok_i + j)
                active_vecs.append(set_s[key][j])
                tokens_out.append(
                    {
                        "tok_idx": tok_i + j,
                        "kind": kind,
                        "label": label,
                        "x": round(float(xy[0]), 2),
                        "y": round(float(xy[1]), 2),
                        "owner": owner,
                    }
                )
            tok_i += set_s[key].shape[0]

        mat_np = torch.stack(active_vecs, dim=0).cpu().numpy()
        self._last_frame_cache = {
            "active_tok_ids": active_tok_ids,
            "tok_id_to_compact": {tid: idx for idx, tid in enumerate(active_tok_ids)},
            "states_np": mat_np,
        }

        return {
            "units": units_out,
            "tokens": tokens_out,
        }

    def query_token_details(self, tok_idx: int) -> dict[str, Any]:
        """Instant (`<1ms`) `L0` embedding cosine similarity drilldown for clicked `tok_idx`."""
        with self.lock:
            cache = self._last_frame_cache
            if not cache or tok_idx not in cache["tok_id_to_compact"]:
                return {"error": f"Token {tok_idx} not in active cache"}
            c_idx = cache["tok_id_to_compact"][tok_idx]
            active_ids = cache["active_tok_ids"]
            st = cache["states_np"]
            v_self = st[c_idx]
            norms = np.linalg.norm(st, axis=-1) * max(1e-8, float(np.linalg.norm(v_self)))
            cos_sim = (st @ v_self) / np.maximum(norms, 1e-8)
            cos_by_tok = {
                int(active_ids[i]): round(float(cos_sim[i]), 4) for i in range(len(active_ids))
            }
            top_idx = [i for i in np.argsort(-cos_sim)[:16] if active_ids[i] != tok_idx]
            neighbors = [
                {"tok_idx": int(active_ids[i]), "similarity": round(float(cos_sim[i]), 4)}
                for i in top_idx
            ]
            return {
                "tok_idx": tok_idx,
                "cosine_similarity": cos_by_tok,
                "neighbors": neighbors,
            }

    def _extract_map_payload(
        self, g: Game, b: dict[str, torch.Tensor], f_curr: int
    ) -> dict[str, Any]:
        """Extracts terrain height, pathability, buildability, P1/P2 visibility, creep, and `.s2ma` metadata."""
        x0, y0, x1, y1 = [int(v) for v in g.playable]
        pw, ph = x1 - x0, y1 - y0
        cx, cy = float(g.center[0]), float(g.center[1])
        hx, hy = float(g.half[0]), float(g.half[1])

        h_grid = g.static_grid[:, :, 0].astype(np.uint8)
        live = b["grid"][0, f_curr].detach().cpu().numpy()

        G_vis = 80
        ys = np.linspace(0, ph - 1, G_vis).astype(int)
        xs = np.linspace(0, pw - 1, G_vis).astype(int)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        map_hash = g.meta.get("map_hash", "")
        map_name = g.meta.get("map", "")
        s2ma_info = self.s2ma_cache.get_map_objects(map_hash, map_name)

        return {
            "map_name": map_name,
            "map_size": [int(g.W), int(g.H)],
            "playable": [x0, y0, x1, y1],
            "center": [round(cx, 2), round(cy, 2)],
            "half": [round(hx, 2), round(hy, 2)],
            "grid_res": G_vis,
            "height": h_grid[yy, xx].tolist(),
            "pathable": live[yy, xx, 3].astype(int).tolist(),
            "buildable": live[yy, xx, 4].astype(int).tolist(),
            "creep": np.maximum(live[yy, xx, 2], live[yy, xx, 7]).astype(int).tolist(),
            "p1_vis": live[yy, xx, 0].astype(int).tolist(),
            "p2_vis": live[yy, xx, 5].astype(int).tolist(),
            "s2ma": s2ma_info,
        }
