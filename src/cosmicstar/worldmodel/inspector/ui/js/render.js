// ============================================================================
// RENDER ORCHESTRATION
// ============================================================================
function renderAll() {
  if (!FRAME) return;
  renderSelectionBar();
  renderLiveUnitsPanel();
  renderTokenNeighborsPanel();
  renderMap();
  renderTimeline();
  renderHUDAndForces();
}

function renderSelectionBar() {
  if (!FRAME) return;
  const chipUnit = document.getElementById("selChipUnit");
  const btnULeft = document.getElementById("btnDeselectUnitLeft");
  const btnUMap = document.getElementById("btnDeselectUnitMap");
  if (SELECTED_UNIT_ROW !== null) {
    const u = FRAME.units.find(x => x.row === SELECTED_UNIT_ROW);
    chipUnit.textContent = u ? `Unit: P${u.owner} ${u.name} #${u.row} ✕` : `Unit: #${SELECTED_UNIT_ROW} ✕`;
    chipUnit.classList.add("active");
    if (btnULeft) btnULeft.style.display = "";
    if (btnUMap) btnUMap.style.display = "";
  } else {
    chipUnit.textContent = "Unit: None";
    chipUnit.classList.remove("active");
    if (btnULeft) btnULeft.style.display = "none";
    if (btnUMap) btnUMap.style.display = "none";
  }

  const chipGroup = document.getElementById("selChipGroup");
  if (chipGroup) {
    if (SELECTED_GROUP_KEY && SELECTED_GROUP_ROWS.size > 0) {
      chipGroup.style.display = "inline-flex";
      chipGroup.textContent = `Group: ${SELECTED_GROUP_KEY.replace("_", " ")} (${SELECTED_GROUP_ROWS.size}) ✕`;
      chipGroup.classList.add("active");
    } else {
      chipGroup.style.display = "none";
      chipGroup.classList.remove("active");
    }
  }
}

function renderLiveUnitsPanel() {
  const tbody = document.getElementById("contribUnitsTableBody");
  const titleEl = document.getElementById("contribUnitsTitle");
  const badgeEl = document.getElementById("contribCountBadge");
  const sumEl = document.getElementById("contribTypeSummary");
  if (!tbody || !FRAME) return;

  const ownFilterVal = document.getElementById("contribOwnerFilter").value;
  const sortMode = document.getElementById("contribSortMode").value;
  const isPlayerFilter = ownFilterVal === "players";
  const ownFilter = (ownFilterVal === "all" || ownFilterVal === "players") ? null : parseInt(ownFilterVal, 10);

  const rows = [];
  let maxDelta = 1e-6;
  FRAME.units.forEach(u => {
    if (isPlayerFilter && u.owner !== 1 && u.owner !== 2) return;
    if (ownFilter !== null && u.owner !== ownFilter) return;
    if (SELECTED_GROUP_ROWS.size > 0 && !SELECTED_GROUP_ROWS.has(u.row)) return;
    if ((u.pred_delta || 0) > maxDelta) maxDelta = u.pred_delta;
    rows.push(u);
  });

  rows.sort((a, b) => {
    if (sortMode === "norm") return (b.emb_norm || 0) - (a.emb_norm || 0);
    if (sortMode === "value") return (b.value || 0) - (a.value || 0);
    if (sortMode === "hp") return ((b.hp || 0) + (b.shield || 0)) - ((a.hp || 0) + (a.shield || 0));
    return (b.pred_delta || 0) - (a.pred_delta || 0);
  });

  if (titleEl) {
    titleEl.textContent = SELECTED_GROUP_KEY
      ? `Group ${SELECTED_GROUP_KEY.replace("_", " ")}`
      : (isPlayerFilter ? "Player Units (P1+P2)" : "Live Units on Map");
  }
  if (badgeEl) badgeEl.textContent = `${rows.length}u`;
  if (sumEl) {
    sumEl.innerHTML = `Showing <b>${rows.length}</b> live units. Click any unit to inspect its 256D L0 Physics embedding neighbors.`;
  }

  tbody.innerHTML = "";
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-secondary);text-align:center;padding:12px;">No matching units on this frame.</td></tr>`;
    return;
  }

  rows.slice(0, 100).forEach(u => {
    const isSel = u.row === SELECTED_UNIT_ROW;
    const tr = document.createElement("tr");
    if (isSel) tr.classList.add("selected-row");
    const ownCol = u.owner === 1 ? "var(--p1)" : (u.owner === 2 ? "var(--p2)" : "#fbbf24");
    const ownTxt = u.owner === 1 ? "P1" : (u.owner === 2 ? "P2" : "Neu");
    const barPct = Math.round(Math.min(100, ((u.pred_delta || 0) / maxDelta) * 100));

    tr.innerHTML = `
      <td style="white-space:nowrap; font-weight:${isSel ? '700' : '400'};">
        ${escapeHtml(u.name)} <span style="color:var(--text-muted)">#${u.row}</span>${isSel ? ' <span style="color:#f87171;">✕</span>' : ''}
      </td>
      <td style="color:${ownCol}; font-weight:600;">${ownTxt}</td>
      <td style="white-space:nowrap;">
        <span>${(u.pred_delta || 0).toFixed(2)}</span>
        <div class="bar-mini-wrap"><div class="bar-mini-fill" style="width:${barPct}%;"></div></div>
      </td>
      <td style="white-space:nowrap;">${Math.round(u.hp)}/${Math.round(u.hp_max)}</td>
      <td style="color:var(--text-secondary); white-space:nowrap;">${u.value || 0}</td>
      <td style="color:var(--text-secondary); max-width:75px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
        ${escapeHtml((u.order_abil || "").split("/").pop())}
      </td>
    `;
    tr.addEventListener("click", async () => {
      if (SELECTED_UNIT_ROW === u.row) deselectUnit();
      else await selectUnitOrToken(u.row, u.tok_idx);
    });
    tbody.appendChild(tr);
  });
}

function renderTokenNeighborsPanel() {
  const badge = document.getElementById("tokNeighborBadge");
  const body = document.getElementById("tokNeighborBody");
  if (!badge || !body || !FRAME) return;
  if (!TOKEN_DETAILS || !TOKEN_DETAILS.neighbors) {
    badge.textContent = "None selected";
    body.innerHTML = "Select a unit to inspect its nearest L0 Physics embedding neighbors on the current frame.";
    return;
  }
  const tokMap = new Map(FRAME.tokens.map(t => [t.tok_idx, t]));
  const selfTok = tokMap.get(TOKEN_DETAILS.tok_idx);
  badge.textContent = selfTok ? selfTok.label : `Token #${TOKEN_DETAILS.tok_idx}`;
  body.innerHTML = TOKEN_DETAILS.neighbors.slice(0, 12).map(nb => {
    const t = tokMap.get(nb.tok_idx);
    const lbl = t ? `${t.owner === 1 ? "P1 " : (t.owner === 2 ? "P2 " : "")}${t.label}` : `Token #${nb.tok_idx}`;
    const col = t && t.owner === 1 ? "var(--p1)" : (t && t.owner === 2 ? "var(--p2)" : "#cbd5e1");
    return `<div style="display:flex;justify-content:space-between;padding:2px 4px;border-bottom:1px solid rgba(51,65,85,0.35);">
      <span style="color:${col};">${escapeHtml(lbl)}</span>
      <span style="font-family:var(--font-mono);color:#a5b4fc;">cos=${nb.similarity.toFixed(3)}</span>
    </div>`;
  }).join("");
}
