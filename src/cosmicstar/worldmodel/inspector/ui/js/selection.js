// ============================================================================
// DESELECTION & SELECTION HELPERS
// ============================================================================
async function selectUnitOrToken(unitRow, tokIdx) {
  SELECTED_UNIT_ROW = unitRow;
  SELECTED_TOK_IDX = tokIdx;
  await fetchTokenDetails(SELECTED_TOK_IDX);
  renderAll();
}

function deselectUnit() {
  SELECTED_UNIT_ROW = null;
  SELECTED_TOK_IDX = null;
  TOKEN_DETAILS = null;
  const cMode = document.getElementById("unitColorMode");
  if (cMode && cMode.value === "cos_sim") cMode.value = "owner";
  renderAll();
}

function deselectGroup() {
  SELECTED_GROUP_KEY = null;
  SELECTED_GROUP_ROWS.clear();
  renderAll();
}

function resetAllSelections() {
  SELECTED_UNIT_ROW = null;
  SELECTED_TOK_IDX = null;
  TOKEN_DETAILS = null;
  SELECTED_GROUP_KEY = null;
  SELECTED_GROUP_ROWS.clear();
  const cMode = document.getElementById("unitColorMode");
  if (cMode && cMode.value === "cos_sim") cMode.value = "owner";
  renderAll();
}
