// ============================================================================
// EVENT LISTENERS & INTERACTION
// ============================================================================
document.getElementById("gameSelect").addEventListener("change", async e => {
  CURRENT_GID = e.target.value;
  COUNTERFACTUAL = { deleted_rows: [], moved_rows: {}, hp_scale: {} };
  await loadGameTimeline(CURRENT_GID);
  const gInfo = CATALOG.find(x => x.gid === CURRENT_GID);
  CURRENT_LOOP = gInfo ? Math.floor(gInfo.duration_loops * 0.45) : 2000;
  await loadFrame(CURRENT_GID, CURRENT_LOOP);
});

document.getElementById("ckptSelect").addEventListener("change", async e => {
  await fetch("/api/checkpoint", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ckpt: e.target.value })
  });
  await loadFrame(CURRENT_GID, CURRENT_LOOP);
});

document.getElementById("loopInput").addEventListener("change", e => {
  loadFrame(CURRENT_GID, parseInt(e.target.value, 10));
});
document.getElementById("winLenSelect").addEventListener("change", () => {
  loadFrame(CURRENT_GID, CURRENT_LOOP);
});

document.getElementById("btnStepBack5s").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP - 112));
document.getElementById("btnStepBack1s").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP - 22));
document.getElementById("btnStepBack1").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP - 4));
document.getElementById("btnStepFwd1").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP + 4));
document.getElementById("btnStepFwd1s").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP + 22));
document.getElementById("btnStepFwd5s").addEventListener("click", () => loadFrame(CURRENT_GID, CURRENT_LOOP + 112));

document.getElementById("btnPlayPause").addEventListener("click", e => {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    e.target.textContent = "▶ Play";
    e.target.classList.remove("active");
  } else {
    e.target.textContent = "⏸ Pause";
    e.target.classList.add("active");
    playTimer = setInterval(() => {
      loadFrame(CURRENT_GID, CURRENT_LOOP + 28);
    }, 350);
  }
});

["fogModeSelect", "unitColorMode", "chkShowNeutrals", "chkDimNeutrals", "chkCreep", "chkS2MA"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => renderMap());
});

document.getElementById("btnResetView").addEventListener("click", () => {
  mapZoom = 1.0;
  mapPanX = 0.0;
  mapPanY = 0.0;
  renderMap();
});

const mapCanvas = document.getElementById("mapCanvas");
let mapMouseDownPos = [0, 0];
let mapDragMoved = false;
let mapPendingTarget = null;

mapCanvas.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  mapZoom = Math.max(0.7, Math.min(6.0, mapZoom * factor));
  renderMap();
});

mapCanvas.addEventListener("mousedown", async e => {
  if (!FRAME) return;
  const rect = mapCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  dragStartMouse = [mx, my];
  mapMouseDownPos = [mx, my];
  mapDragMoved = false;
  mapPendingTarget = null;

  let bestDist = 14.0;
  let clickedUnit = null;
  FRAME.units.forEach(u => {
    const [sx, sy] = worldToCanvas(u.x, u.y, rect.width, rect.height);
    const d = Math.hypot(mx - sx, my - sy);
    if (d < bestDist) {
      bestDist = d;
      clickedUnit = u;
    }
  });

  if (clickedUnit) {
    if (document.getElementById("chkDragMove").checked) {
      SELECTED_UNIT_ROW = clickedUnit.row;
      SELECTED_TOK_IDX = clickedUnit.tok_idx;
      isDraggingUnit = true;
      await fetchTokenDetails(SELECTED_TOK_IDX);
      renderAll();
    } else {
      mapPendingTarget = { type: "unit", unit: clickedUnit };
    }
  } else {
    isDraggingMap = true;
    mapPendingTarget = { type: "empty" };
  }
});

mapCanvas.addEventListener("mousemove", e => {
  if (!FRAME) return;
  const rect = mapCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const [wx, wy] = canvasToWorld(mx, my, rect.width, rect.height);

  if (Math.hypot(mx - mapMouseDownPos[0], my - mapMouseDownPos[1]) > 4) {
    mapDragMoved = true;
  }

  if (isDraggingUnit && SELECTED_UNIT_ROW !== null) {
    const u = FRAME.units.find(x => x.row === SELECTED_UNIT_ROW);
    if (u) {
      u.x = Math.round(wx * 10) / 10;
      u.y = Math.round(wy * 10) / 10;
      renderMap();
    }
    return;
  }
  if (isDraggingMap) {
    mapPanX += mx - dragStartMouse[0];
    mapPanY += my - dragStartMouse[1];
    dragStartMouse = [mx, my];
    renderMap();
    return;
  }

  let nearest = null, bestD = 14.0;
  FRAME.units.forEach(u => {
    const [sx, sy] = worldToCanvas(u.x, u.y, rect.width, rect.height);
    const d = Math.hypot(mx - sx, my - sy);
    if (d < bestD) { bestD = d; nearest = u; }
  });
  const infoEl = document.getElementById("mapCursorInfo");
  if (nearest) {
    infoEl.textContent = `(${wx.toFixed(1)}, ${wy.toFixed(1)}) • P${nearest.owner} ${nearest.name} #${nearest.row} | HP:${nearest.hp}/${nearest.hp_max} | ||Δs||=${(nearest.pred_delta || 0).toFixed(2)}`;
  } else {
    infoEl.textContent = `Map (${wx.toFixed(1)}, ${wy.toFixed(1)})`;
  }
});

window.addEventListener("mouseup", async () => {
  if (isDraggingUnit && SELECTED_UNIT_ROW !== null && FRAME) {
    isDraggingUnit = false;
    const u = FRAME.units.find(x => x.row === SELECTED_UNIT_ROW);
    if (u) {
      COUNTERFACTUAL.moved_rows[u.row] = [u.x, u.y];
      await loadFrame(CURRENT_GID, CURRENT_LOOP);
    }
  }
  isDraggingMap = false;

  if (!mapDragMoved && mapPendingTarget) {
    if (mapPendingTarget.type === "unit") {
      const u = mapPendingTarget.unit;
      if (SELECTED_UNIT_ROW === u.row) deselectUnit();
      else await selectUnitOrToken(u.row, u.tok_idx);
    } else if (mapPendingTarget.type === "empty") {
      if (SELECTED_UNIT_ROW !== null || SELECTED_TOK_IDX !== null) deselectUnit();
    }
  }
  mapPendingTarget = null;
});

const bindClick = (id, fn) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("click", fn);
};

bindClick("btnResetAllSelections", resetAllSelections);
bindClick("selChipUnit", deselectUnit);
bindClick("selChipGroup", deselectGroup);
bindClick("btnDeselectUnitLeft", deselectUnit);
bindClick("btnDeselectUnitMap", deselectUnit);

window.addEventListener("keydown", e => {
  if (e.key === "Escape") resetAllSelections();
});

["timelineAdvCanvas", "timelineHpCanvas"].forEach(cid => {
  document.getElementById(cid).addEventListener("click", e => {
    if (!TIMELINE) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const padL = 44, padR = 12;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
    const idx = Math.min(TIMELINE.loops.length - 1, Math.max(0, Math.round(frac * (TIMELINE.loops.length - 1))));
    loadFrame(CURRENT_GID, TIMELINE.loops[idx]);
  });
});

["contribOwnerFilter", "contribSortMode"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => renderLiveUnitsPanel());
});

window.addEventListener("resize", () => renderAll());
initApp();
