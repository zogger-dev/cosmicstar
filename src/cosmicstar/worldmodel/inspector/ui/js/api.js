// ============================================================================
// INITIALIZATION & API CALLS
// ============================================================================
async function initApp() {
  const res = await fetch("/api/init");
  const data = await res.json();
  CATALOG = data.games;

  const gSel = document.getElementById("gameSelect");
  gSel.innerHTML = "";
  const grpUnseen = document.createElement("optgroup");
  grpUnseen.label = "Unseen Validation Games";
  const grpTrain = document.createElement("optgroup");
  grpTrain.label = "Training Games";

  CATALOG.forEach(g => {
    const opt = document.createElement("option");
    opt.value = g.gid;
    const p1n = unescapeHtml(g.p1_name);
    const p2n = unescapeHtml(g.p2_name);
    const winTag = g.winner === 1 ? `P1 ${p1n}` : (g.winner === 2 ? `P2 ${p2n}` : "Draw");
    const mapNm = g.map || g.map_name || "Map";
    const durS = g.duration_s || g.duration_sec || 0;
    opt.textContent = `[${mapNm}] ${p1n} (${(g.p1_race || "?")[0]}) vs ${p2n} (${(g.p2_race || "?")[0]}) — ${fmtTime(durS)} (Win: ${winTag})`;
    if (g.subset === "unseen_games") grpUnseen.appendChild(opt);
    else grpTrain.appendChild(opt);
  });
  gSel.appendChild(grpUnseen);
  gSel.appendChild(grpTrain);

  const cSel = document.getElementById("ckptSelect");
  cSel.innerHTML = "";
  (data.checkpoints.l0 || []).forEach(p => {
    const opt = document.createElement("option");
    opt.value = p;
    const parts = p.split("/");
    opt.textContent = `L0: ${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
    if (p === data.active_ckpt) opt.selected = true;
    cSel.appendChild(opt);
  });

  if (CATALOG.length > 0) {
    CURRENT_GID = CATALOG[0].gid;
    CURRENT_LOOP = Math.min(2500, Math.floor(CATALOG[0].duration_loops * 0.45));
    document.getElementById("loopInput").value = CURRENT_LOOP;
    await loadGameTimeline(CURRENT_GID);
    await loadFrame(CURRENT_GID, CURRENT_LOOP);
  }
}

async function loadGameTimeline(gid) {
  const res = await fetch(`/api/game/${gid}/timeline`);
  TIMELINE = await res.json();
  renderTimeline();
}

function hasCounterfactuals() {
  return (
    COUNTERFACTUAL.deleted_rows.length > 0 ||
    Object.keys(COUNTERFACTUAL.moved_rows).length > 0 ||
    Object.keys(COUNTERFACTUAL.hp_scale).length > 0
  );
}

let isLoadingFrame = false;
let pendingFrameReq = null;

async function loadFrame(gid, loop_t) {
  if (isLoadingFrame) {
    pendingFrameReq = [gid, loop_t];
    return;
  }
  isLoadingFrame = true;
  const badge = document.getElementById("latencyBadge");
  badge.style.borderColor = "#f59e0b";
  badge.style.color = "#fbbf24";

  try {
    const winLen = parseInt(document.getElementById("winLenSelect").value, 10);
    let res;
    if (hasCounterfactuals()) {
      res = await fetch(`/api/game/${gid}/frame/${loop_t}?window=${winLen}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(COUNTERFACTUAL)
      });
    } else {
      res = await fetch(`/api/game/${gid}/frame/${loop_t}?window=${winLen}`);
    }
    FRAME = await res.json();
    CURRENT_LOOP = FRAME.loop_t;
    document.getElementById("loopInput").value = CURRENT_LOOP;
    badge.textContent = `${Math.round(FRAME.elapsed_ms)} ms`;
    badge.style.borderColor = "var(--border-solid)";
    badge.style.color = "#10b981";

    const aliveRows = new Set(FRAME.units.map(u => u.row));
    if (SELECTED_UNIT_ROW !== null && !aliveRows.has(SELECTED_UNIT_ROW)) {
      SELECTED_UNIT_ROW = null;
      SELECTED_TOK_IDX = null;
    } else if (SELECTED_UNIT_ROW !== null) {
      const u = FRAME.units.find(x => x.row === SELECTED_UNIT_ROW);
      if (u) SELECTED_TOK_IDX = u.tok_idx;
    }

    await fetchTokenDetails(SELECTED_TOK_IDX);
    renderAll();
  } finally {
    isLoadingFrame = false;
    if (pendingFrameReq) {
      const [nextGid, nextLoop] = pendingFrameReq;
      pendingFrameReq = null;
      loadFrame(nextGid, nextLoop);
    }
  }
}

async function fetchTokenDetails(tokIdx) {
  if (tokIdx === null || tokIdx === undefined || tokIdx < 0) {
    TOKEN_DETAILS = null;
    return;
  }
  const res = await fetch(`/api/token/${tokIdx}`);
  TOKEN_DETAILS = await res.json();
}
