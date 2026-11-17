// ============================================================================
// PANEL 1: 2D BATTLEFIELD MAP CANVAS (TERRAIN, FOG, CREEP, .S2MA, LIVING UNITS)
// ============================================================================
function worldToCanvas(wx, wy, w, h) {
  const [x0, y0, x1, y1] = FRAME.map.playable;
  const pw = x1 - x0;
  const ph = y1 - y0;
  const scale = Math.min(w / pw, h / ph) * 0.94 * mapZoom;
  const cx = (x0 + x1) * 0.5;
  const cy = (y0 + y1) * 0.5;
  const sx = w * 0.5 + (wx - cx) * scale + mapPanX;
  const sy = h * 0.5 - (wy - cy) * scale + mapPanY;
  return [sx, sy, scale];
}

function canvasToWorld(sx, sy, w, h) {
  const [x0, y0, x1, y1] = FRAME.map.playable;
  const pw = x1 - x0;
  const ph = y1 - y0;
  const scale = Math.min(w / pw, h / ph) * 0.94 * mapZoom;
  const cx = (x0 + x1) * 0.5;
  const cy = (y0 + y1) * 0.5;
  const wx = cx + (sx - w * 0.5 - mapPanX) / scale;
  const wy = cy - (sy - h * 0.5 - mapPanY) / scale;
  return [wx, wy];
}

function renderMap() {
  const canvas = document.getElementById("mapCanvas");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!FRAME || !FRAME.map) return;

  const mp = FRAME.map;
  const [x0, y0, x1, y1] = mp.playable;
  const fogMode = document.getElementById("fogModeSelect") ? document.getElementById("fogModeSelect").value : "both";
  const colorMode = document.getElementById("unitColorMode") ? document.getElementById("unitColorMode").value : "owner";
  const showCreep = document.getElementById("chkCreep") ? document.getElementById("chkCreep").checked : true;
  const showS2MA = document.getElementById("chkS2MA") ? document.getElementById("chkS2MA").checked : true;
  const showNeutrals = document.getElementById("chkShowNeutrals") ? document.getElementById("chkShowNeutrals").checked : true;
  const dimNeutrals = document.getElementById("chkDimNeutrals") ? document.getElementById("chkDimNeutrals").checked : true;

  // 1. Render Terrain Height + Creep + Fog-of-War Grid
  const G = mp.grid_res || 80;
  const [tlX, tlY] = worldToCanvas(x0, y1, w, h);
  const [brX, brY] = worldToCanvas(x1, y0, w, h);
  const cellW = (brX - tlX) / G;
  const cellH = (brY - tlY) / G;

  for (let iy = 0; iy < G; iy++) {
    const rowY = G - 1 - iy;
    const hRow = mp.height[rowY] || [];
    const pRow = mp.pathable[rowY] || [];
    const cRow = mp.creep[rowY] || [];
    const v1Row = mp.p1_vis[rowY] || [];
    const v2Row = mp.p2_vis[rowY] || [];
    const sy = tlY + iy * cellH;

    for (let ix = 0; ix < G; ix++) {
      const hv = hRow[ix] || 0;
      const pathOk = pRow[ix] || 0;
      let r = pathOk ? Math.round(18 + hv * 0.22) : Math.round(9 + hv * 0.10);
      let g = pathOk ? Math.round(27 + hv * 0.26) : Math.round(13 + hv * 0.12);
      let bCol = pathOk ? Math.round(42 + hv * 0.30) : Math.round(22 + hv * 0.16);

      if (showCreep && cRow[ix]) {
        r = Math.round(r * 0.55 + 95 * 0.45);
        g = Math.round(g * 0.55 + 32 * 0.45);
        bCol = Math.round(bCol * 0.55 + 125 * 0.45);
      }

      if (fogMode !== "off") {
        const vis = fogMode === "p1" ? v1Row[ix] : (fogMode === "p2" ? v2Row[ix] : Math.max(v1Row[ix] || 0, v2Row[ix] || 0));
        if (!vis) {
          r = Math.round(r * 0.52);
          g = Math.round(g * 0.52);
          bCol = Math.round(bCol * 0.56);
        }
      }

      ctx.fillStyle = `rgb(${r},${g},${bCol})`;
      ctx.fillRect(tlX + ix * cellW, sy, cellW + 0.6, cellH + 0.6);
    }
  }

  // 2. .s2ma AirBlockers & Healing Shrines
  if (showS2MA && mp.s2ma) {
    ctx.save();
    (mp.s2ma.no_fly_zones || []).forEach(nfz => {
      const [sx, sy, sc] = worldToCanvas(nfz.x, nfz.y, w, h);
      ctx.strokeStyle = "rgba(244, 63, 94, 0.55)";
      ctx.fillStyle = "rgba(244, 63, 94, 0.12)";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(4, (nfz.radius || 4.0) * sc), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.setLineDash([]);
    (mp.s2ma.healing_shrines || []).forEach(sh => {
      const [sx, sy, sc] = worldToCanvas(sh.x, sh.y, w, h);
      ctx.strokeStyle = "rgba(52, 211, 153, 0.75)";
      ctx.fillStyle = "rgba(16, 185, 129, 0.18)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(4, (sh.radius || 3.0) * sc), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  }

  // 3. Render Living Units
  let maxDelta = 1e-5;
  FRAME.units.forEach(u => {
    if ((u.pred_delta || 0) > maxDelta) maxDelta = u.pred_delta;
  });

  FRAME.units.forEach(u => {
    const isNeutral = u.owner !== 1 && u.owner !== 2;
    const isSel = u.row === SELECTED_UNIT_ROW;
    const isGroupSel = SELECTED_GROUP_ROWS && SELECTED_GROUP_ROWS.has(u.row);

    if (isNeutral && !showNeutrals && !isSel && !isGroupSel) {
      return;
    }

    const [sx, sy, sc] = worldToCanvas(u.x, u.y, w, h);
    const baseRad = u.radius * sc * (u.structure ? 1.15 : (isNeutral ? 1.05 : 1.35));
    const rad = Math.max(2.6, Math.min(13.0, baseRad));

    ctx.save();
    if (SELECTED_GROUP_ROWS && SELECTED_GROUP_ROWS.size > 0 && !isGroupSel && !isSel) {
      ctx.globalAlpha = 0.28;
    } else if (isNeutral && dimNeutrals && !isSel && !isGroupSel) {
      ctx.globalAlpha = 0.38;
    }

    if (isGroupSel) {
      ctx.strokeStyle = "#facc15";
      ctx.fillStyle = "rgba(250, 204, 21, 0.28)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      if (u.structure) ctx.rect(sx - rad - 3, sy - rad - 3, (rad + 3) * 2, (rad + 3) * 2);
      else ctx.arc(sx, sy, rad + 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    const isMutedNeutral = isNeutral && dimNeutrals && !isSel && !isGroupSel;
    let fillCol = "#fbbf24";
    if (isMutedNeutral && colorMode === "owner") {
      fillCol = "rgba(217, 119, 6, 0.35)";
    } else if (colorMode === "owner") {
      fillCol = u.owner === 1 ? "#ef4444" : (u.owner === 2 ? "#3b82f6" : "#fbbf24");
    } else if (colorMode === "pca_rgb") {
      const rgb = u.pca_rgb || [160, 160, 160];
      fillCol = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    } else if (colorMode === "pred_delta") {
      const t = Math.min(1.0, (u.pred_delta || 0) / maxDelta);
      fillCol = u.owner === 1
        ? `rgb(${Math.round(180 + 75 * t)}, ${Math.round(40 + 90 * (1 - t))}, 50)`
        : (u.owner === 2 ? `rgb(50, ${Math.round(90 + 90 * t)}, ${Math.round(190 + 65 * t)})` : "rgba(217, 119, 6, 0.45)");
    } else if (colorMode === "cos_sim" && TOKEN_DETAILS && TOKEN_DETAILS.cosine_similarity) {
      const cs = TOKEN_DETAILS.cosine_similarity[u.tok_idx] || 0.0;
      const t = Math.max(0, Math.min(1, (cs + 0.2) / 1.2));
      fillCol = `rgb(${Math.round(40 + 210 * t)}, ${Math.round(60 + 140 * t)}, ${Math.round(240 - 120 * t)})`;
    }

    ctx.fillStyle = fillCol;
    ctx.strokeStyle = isSel
      ? "#ffffff"
      : (isGroupSel ? "#facc15" : (isMutedNeutral ? "rgba(180, 83, 9, 0.35)" : (u.flying ? "#e879f9" : "rgba(15, 23, 42, 0.85)")));
    ctx.lineWidth = isSel ? 2.8 : (isGroupSel ? 2.2 : (isMutedNeutral ? 0.7 : (u.flying ? 1.5 : 1.0)));

    ctx.beginPath();
    if (u.structure) ctx.rect(sx - rad, sy - rad, rad * 2, rad * 2);
    else ctx.arc(sx, sy, rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  });

  const s2maBadge = mp.s2ma && mp.s2ma.found_s2ma
    ? ` | .s2ma NFZ:${mp.s2ma.no_fly_zones.length} Shrines:${mp.s2ma.healing_shrines.length}`
    : "";
  document.getElementById("mapOverlayTop").textContent =
    `${mp.map_name} • t=${fmtTime(FRAME.time_s)} (Loop ${FRAME.loop_t}) • Live Units: ${FRAME.units.length}${s2maBadge}`;
}
