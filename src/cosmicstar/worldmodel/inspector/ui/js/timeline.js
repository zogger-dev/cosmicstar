// ============================================================================
// PANEL 2: MATCH ARMY VALUE & SUPPLY TIMELINE SCRUBBER
// ============================================================================
function renderTimeline() {
  if (!TIMELINE || !TIMELINE.t_sec) return;
  const N = TIMELINE.t_sec.length;
  const tMax = TIMELINE.t_sec[N - 1] || 1;
  const lead = TIMELINE.army_lead || [];
  const sup1 = TIMELINE.p1_supply || [];
  const sup2 = TIMELINE.p2_supply || [];

  // Top Canvas: Army Resource Value Lead (k minerals+gas)
  const { ctx: c1, w: w1, h: h1 } = setupHiDPICanvas(document.getElementById("timelineAdvCanvas"));
  c1.clearRect(0, 0, w1, h1);
  const padL = 44, padR = 12, padT = 8, padB = 16;
  const pw = w1 - padL - padR;
  const ph = h1 - padT - padB;

  let maxA = 0.5;
  for (let i = 0; i < N; i++) {
    maxA = Math.max(maxA, Math.abs(lead[i] || 0));
  }
  maxA *= 1.12;

  const xOf = sec => padL + (sec / tMax) * pw;
  const yOf = val => padT + ph * (0.5 - 0.5 * (val / maxA));

  c1.strokeStyle = "rgba(148, 163, 184, 0.3)";
  c1.beginPath();
  c1.moveTo(padL, yOf(0));
  c1.lineTo(padL + pw, yOf(0));
  c1.stroke();

  c1.lineWidth = 1.8;
  for (let i = 0; i < N - 1; i++) {
    const xA = xOf(TIMELINE.t_sec[i]);
    const yA = yOf(lead[i] || 0);
    const xB = xOf(TIMELINE.t_sec[i + 1]);
    const yB = yOf(lead[i + 1] || 0);
    const avgVal = ((lead[i] || 0) + (lead[i + 1] || 0)) * 0.5;
    c1.strokeStyle = avgVal >= 0 ? "#ef4444" : "#3b82f6";
    c1.beginPath();
    c1.moveTo(xA, yA);
    c1.lineTo(xB, yB);
    c1.stroke();
  }

  const curSec = CURRENT_LOOP / 22.4;
  const px = xOf(curSec);
  c1.strokeStyle = "#facc15";
  c1.lineWidth = 1.5;
  c1.beginPath();
  c1.moveTo(px, padT);
  c1.lineTo(px, padT + ph);
  c1.stroke();

  c1.fillStyle = "#ef4444";
  c1.font = "10px monospace";
  c1.fillText(`+${maxA.toFixed(1)}k P1`, 2, padT + 8);
  c1.fillStyle = "#3b82f6";
  c1.fillText(`-${maxA.toFixed(1)}k P2`, 2, padT + ph);

  // Bottom Canvas: Total Supply (P1 vs P2)
  const { ctx: c2, w: w2, h: h2 } = setupHiDPICanvas(document.getElementById("timelineHpCanvas"));
  c2.clearRect(0, 0, w2, h2);
  const ph2 = h2 - padT - padB;
  let maxSup = 20.0;
  for (let i = 0; i < N; i++) {
    maxSup = Math.max(maxSup, sup1[i] || 0, sup2[i] || 0);
  }
  maxSup *= 1.1;
  const ySup = v => padT + ph2 * (1.0 - v / maxSup);

  const drawCurve = (arr, col) => {
    c2.strokeStyle = col;
    c2.lineWidth = 1.5;
    c2.beginPath();
    for (let i = 0; i < N; i++) {
      const x = xOf(TIMELINE.t_sec[i]);
      const y = ySup(arr[i] || 0);
      if (i === 0) c2.moveTo(x, y);
      else c2.lineTo(x, y);
    }
    c2.stroke();
  };
  drawCurve(sup1, "#ef4444");
  drawCurve(sup2, "#3b82f6");

  c2.strokeStyle = "#facc15";
  c2.beginPath();
  c2.moveTo(px, padT);
  c2.lineTo(px, padT + ph2);
  c2.stroke();

  c2.fillStyle = "#94a3b8";
  c2.font = "10px monospace";
  c2.fillText("Supply", 2, padT + 10);
  for (let m = 0; m <= Math.floor(tMax / 120); m++) {
    const s = m * 120;
    const x = xOf(s);
    c2.fillText(fmtTime(s), x - 12, h2 - 3);
  }
}
