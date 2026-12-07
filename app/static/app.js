import { $, $$, api, ApiError, chartOrTable, dataTable, fmt, h, hBarChart, initThemeToggle } from "/static/ui.js";

const FEATURES = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);
const state = { model: null, samples: null, threshold: 0.5 };
initThemeToggle($("#theme-toggle"));

// ---------------------------------------------------------------- tabs
const tabs = $$(".tab");
function showTab(name) {
  tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  $$("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== name; });
  if (name === "drift") refreshDrift();
  if (name === "model" && state.model) renderModel(state.model);
  history.replaceState(null, "", `#${name}`);
}
tabs.forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));

// ---------------------------------------------------------------- startup
const ready = Promise.all([
  api("/model").then(({ data }) => {
    state.model = data;
    state.threshold = data.threshold;
    $("#model-badge").textContent = `${data.model_name} · threshold ${fmt.pct(data.threshold)}`;
  }).catch(() => { $("#model-badge").textContent = "Model unavailable"; }),
  fetch("/static/samples.json").then((r) => r.json()).then((s) => {
    const idx = Object.fromEntries(s.columns.map((c, i) => [c, i]));
    const toTx = (row) => ({ ...Object.fromEntries(s.columns.slice(0, -1).map((c) => [c, row[idx[c]]])), label: row[idx.Class] });
    state.samples = { train: s.train.map(toTx), test: s.test.map(toTx), note: s.note };
  }),
]);

buildFeatureGrid();
ready.then(() => {
  loadExample("fraud");
  showTab((location.hash || "#score").slice(1));
});

// ================================================================ SCORE
function buildFeatureGrid() {
  $("#feature-grid").append(...FEATURES.map((f) => h("label", {},
    h("span", { text: f }),
    h("input", { type: "number", step: "any", id: `f-${f}`, required: true, "aria-label": f }))));
}

function loadExample(kind) {
  const pool = state.samples.test;
  const candidates = kind === "random" ? pool : pool.filter((t) => (kind === "fraud" ? t.label === 1 : t.label === 0));
  const tx = candidates[Math.floor(Math.random() * candidates.length)];
  FEATURES.forEach((f) => { $(`#f-${f}`).value = tx[f]; });
  $("#tx-amount").value = tx.Amount;
  $("#tx-id").value = `demo-${Math.random().toString(36).slice(2, 8)}`;
  $("#sample-note").textContent = `Loaded a held-out transaction that was actually ${tx.label ? "fraud" : "legitimate"}.`;
}
$("#ex-legit").onclick = () => loadExample("legit");
$("#ex-fraud").onclick = () => loadExample("fraud");
$("#ex-random").onclick = () => loadExample("random");

$("#score-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = $("#score-error");
  err.hidden = true;
  const body = { Amount: Number($("#tx-amount").value) };
  for (const f of FEATURES) body[f] = Number($(`#f-${f}`).value);
  const id = $("#tx-id").value.trim();
  if (id) body.transaction_id = id;
  const btn = $("#score-btn");
  btn.disabled = true;
  $("#decision").classList.add("loading-frame");
  try {
    const { data } = await api("/score?explain=always&top_k=6", { method: "POST", body });
    renderDecision(data, body);
  } catch (ex) {
    err.textContent = ex instanceof ApiError ? `Rejected by the API (${ex.status}): ${ex.message}` : "Could not reach the API.";
    err.hidden = false;
  } finally {
    btn.disabled = false;
    $("#decision").classList.remove("loading-frame");
  }
});

function renderDecision(r, tx) {
  const flagged = r.decision === "flag";
  const p = r.fraud_probability;
  const level = flagged ? "critical" : p >= r.threshold / 2 ? "warning" : "";
  const card = $("#decision");
  const chart = h("div");
  card.replaceChildren(
    h("div", { class: "decision-head" },
      h("div", {},
        h("div", { class: "small muted", text: r.transaction_id ? `Transaction ${r.transaction_id} · ${fmt.money(tx.Amount)}` : fmt.money(tx.Amount) }),
        h("div", { class: "hero", text: fmt.pct(p) }),
        h("div", { class: "prob-label", text: "Estimated fraud probability" }),
      ),
      h("span", { class: `badge decision-badge ${flagged ? "critical" : "good"}`, text: flagged ? "Flag for review" : "Approve" }),
    ),
    h("div", { class: "meter-wrap" },
      h("div", { class: "meter", role: "meter", "aria-valuemin": 0, "aria-valuemax": 1, "aria-valuenow": p, "aria-label": "Fraud probability" },
        h("div", { class: `meter-fill ${level}`, style: { width: `${Math.max(1, p * 100)}%` } }),
        h("div", { class: "meter-marker", style: { left: `calc(${r.threshold * 100}% - 1px)` }, title: "Decision threshold" }),
      ),
      h("div", { class: "meter-legend" },
        h("span", { text: "0%" }),
        h("span", { text: `Threshold ${fmt.pct(r.threshold)} (minimises expected cost)` }),
        h("span", { text: "100%" }),
      ),
    ),
    h("hr", { class: "divider" }),
    h("h3", { text: "What drove this score" }),
    h("div", { class: "legend", style: { marginTop: "8px" } },
      h("span", {}, h("i", { style: { background: "var(--div-pos)" } }), "Raises fraud risk"),
      h("span", {}, h("i", { style: { background: "var(--div-neg)" } }), "Lowers fraud risk"),
    ),
    chart,
    h("p", { class: "explain-note", text: "SHAP contributions in log-odds, largest first. V1–V28 are anonymised PCA components of the original card data, so they have no plain-language names." }),
  );
  reasonsChart(chart, r.reasons || []);
}

function reasonsChart(host, reasons) {
  hBarChart(host, reasons.map((x) => ({
    label: `${x.feature} = ${x.feature === "Amount" ? fmt.money(x.value) : fmt.num(x.value, 2)}`,
    value: x.contribution,
    valueText: `${x.contribution > 0 ? "+" : ""}${fmt.num(x.contribution, 2)}`,
    color: x.contribution > 0 ? "--div-pos" : "--div-neg",
    extra: x.contribution > 0 ? "Raises fraud risk" : "Lowers fraud risk",
  })), { format: (v) => fmt.num(v, 1), ariaLabel: "SHAP contributions", maxLabel: 190 });
}

// ================================================================ LIVE MONITOR
const sim = { timer: null, stats: null, feed: [], cursor: 0 };
function resetStats() {
  sim.stats = { scored: 0, flagged: 0, tp: 0, fp: 0, frauds: 0, started: null };
  sim.feed = [];
  sim.cursor = 0;
  renderStats();
  $("#feed tbody").replaceChildren(h("tr", {}, h("td", { colspan: 6, class: "muted", text: "Start the stream to see decisions." })));
}
resetStats();

function simNote() {
  const src = $("#sim-source").value;
  const base = state.samples?.note || "";
  $("#sim-note").textContent = src === "train"
    ? `Replays transactions from the training period, so feature distributions match the model's reference. ${base}`
    : `Replays transactions from the later, held-out period. Expect real drift on V1, V3 and V28 (time-of-day effects). ${base}`;
}
$("#sim-source").addEventListener("change", simNote);
ready.then(simNote);

$("#sim-toggle").addEventListener("click", () => (sim.timer ? stopSim() : startSim()));
$("#sim-reset").addEventListener("click", async () => {
  stopSim();
  resetStats();
  await api("/drift/reset", { method: "POST" }).catch(() => {});
  $("#feed-detail").replaceChildren(...detailEmpty());
});

function startSim() {
  sim.stats.started ??= performance.now();
  $("#sim-toggle").textContent = "Pause stream";
  const tick = 1000; // one batch per second
  const step = async () => {
    const perSec = Number($("#sim-speed").value);
    const pool = state.samples[$("#sim-source").value];
    const shift = $("#sim-shift").checked ? 5 : 1;
    const batch = [];
    for (let i = 0; i < perSec; i++) {
      const t = pool[sim.cursor++ % pool.length];
      batch.push({ ...t, Amount: Math.round(t.Amount * shift * 100) / 100, transaction_id: `tx-${String(sim.stats.scored + i + 1).padStart(5, "0")}` });
    }
    try {
      const payload = batch.map(({ label, ...tx }) => tx);
      const { data } = await api("/score/batch?explain=flagged&top_k=5", { method: "POST", body: { transactions: payload } });
      data.results.forEach((r, i) => record(r, batch[i]));
      renderStats();
      renderFeed(data.results.length);
    } catch (ex) {
      stopSim();
      $("#sim-note").textContent = `Stream stopped: ${ex.message}`;
    }
  };
  step();
  sim.timer = setInterval(step, tick);
}

function stopSim() {
  clearInterval(sim.timer);
  sim.timer = null;
  $("#sim-toggle").textContent = "Start stream";
}

function record(r, tx) {
  const s = sim.stats;
  const flagged = r.decision === "flag";
  s.scored++;
  s.frauds += tx.label;
  if (flagged) { s.flagged++; if (tx.label) s.tp++; else s.fp++; }
  sim.feed.unshift({ ...r, amount: tx.Amount, label: tx.label, at: new Date() });
  sim.feed.length = Math.min(sim.feed.length, 60);
}

function renderStats() {
  const s = sim.stats;
  const secs = s.started ? (performance.now() - s.started) / 1000 : 0;
  $("#t-scored").textContent = fmt.int(s.scored);
  $("#t-rate").textContent = secs > 1 ? `${fmt.num(s.scored / secs, 1)} per second` : "—";
  $("#t-flagged").textContent = fmt.int(s.flagged);
  $("#t-flag-rate").textContent = s.scored ? `${fmt.pct(s.flagged / s.scored)} of traffic` : "—";
  $("#t-caught").textContent = `${fmt.int(s.tp)} of ${fmt.int(s.frauds)}`;
  $("#t-recall").textContent = s.frauds ? `${fmt.pct(s.tp / s.frauds)} recall` : "—";
  $("#t-fp").textContent = fmt.int(s.fp);
  $("#t-precision").textContent = s.flagged ? `${fmt.pct(s.tp / s.flagged)} of flags were fraud` : "—";
}

function renderFeed(fresh) {
  const rows = sim.feed.slice(0, 40).map((r, i) => {
    const flagged = r.decision === "flag";
    const tr = h("tr", { class: `${flagged ? "flagged" : ""} ${i < fresh ? "new-row" : ""}`, tabindex: flagged ? 0 : null },
      h("td", { class: "num", text: r.at.toLocaleTimeString() }),
      h("td", { class: "mono", text: r.transaction_id }),
      h("td", { class: "n", text: fmt.money(r.amount) }),
      h("td", { class: "n prob" },
        h("span", { class: "pbar" }, h("i", { class: flagged ? "hi" : "", style: { width: `${Math.max(2, r.fraud_probability * 100)}%` } })),
        fmt.pct(r.fraud_probability)),
      h("td", {}, h("span", { class: `badge ${flagged ? "critical" : "good"}`, text: flagged ? "Flagged" : "Approved" })),
      h("td", {}, h("span", { class: `badge ${r.label ? "warning" : "neutral"}`, text: r.label ? "Fraud" : "Legit" })),
    );
    if (flagged) {
      const open = () => showDetail(r, tr);
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    }
    return tr;
  });
  $("#feed tbody").replaceChildren(...rows);
}

function detailEmpty() {
  return [h("div", { class: "card-head" }, h("div", {}, h("h2", { text: "Why it was flagged" }), h("p", { class: "card-sub", text: "Top SHAP contributions" }))),
    h("div", { class: "empty small", text: "Select a flagged transaction in the feed." })];
}

function showDetail(r, tr) {
  $$("#feed tr.selected").forEach((x) => x.classList.remove("selected"));
  tr.classList.add("selected");
  const chart = h("div");
  $("#feed-detail").replaceChildren(
    h("div", { class: "card-head" }, h("div", {},
      h("h2", { text: `Why ${r.transaction_id} was flagged` }),
      h("p", { class: "card-sub", text: `${fmt.money(r.amount)} · fraud probability ${fmt.pct(r.fraud_probability)} · actually ${r.label ? "fraud" : "legitimate"}` }),
    )),
    h("div", { class: "legend" },
      h("span", {}, h("i", { style: { background: "var(--div-pos)" } }), "Raises risk"),
      h("span", {}, h("i", { style: { background: "var(--div-neg)" } }), "Lowers risk")),
    chart,
  );
  reasonsChart(chart, r.reasons || []);
}

// ================================================================ DRIFT
let driftTimer = null;
async function refreshDrift() {
  try {
    const { data } = await api("/drift");
    renderDrift(data);
  } catch {
    $("#drift-status").replaceChildren(h("div", { class: "hint error", text: "Could not load the drift report." }));
  }
  clearTimeout(driftTimer);
  if ($("#drift-auto").checked && !$('[data-panel="drift"]').hidden) driftTimer = setTimeout(refreshDrift, 4000);
}
$("#drift-refresh").addEventListener("click", refreshDrift);
$("#drift-auto").addEventListener("change", refreshDrift);

const LEVEL = {
  stable: { cls: "good", icon: "✓", title: "Stable", text: "Recent traffic looks like the data the model was trained on." },
  moderate: { cls: "warning", icon: "!", title: "Moderate shift", text: "Some features moved. Keep an eye on precision and recall." },
  major: { cls: "critical", icon: "✕", title: "Major shift", text: "Traffic differs a lot from training. Investigate, and consider retraining." },
};

function renderDrift(d) {
  const status = $("#drift-status");
  if (d.status === "insufficient_data") {
    status.replaceChildren(h("div", { class: "status-row" },
      h("div", { class: "banner warning" }, h("div", { class: "banner-icon", text: "!" }),
        h("div", {}, h("strong", { text: "Not enough traffic yet" }),
          h("span", { class: "muted", text: `Drift is measured once ${d.min_samples} transactions have been scored. Use the Live monitor tab to stream some.` }))),
      h("div", { style: { minWidth: "220px" } },
        h("div", { class: "meter" }, h("div", { class: "meter-fill", style: { width: `${(100 * d.samples) / d.min_samples}%` } })),
        h("div", { class: "progress-note", text: `${d.samples} of ${d.min_samples} transactions` })),
    ));
    $("#drift-chart").replaceChildren(h("div", { class: "empty small", text: "The chart appears once enough transactions have been scored." }));
    $("#drift-controls").replaceChildren();
    return;
  }
  const lv = LEVEL[d.status];
  status.replaceChildren(h("div", { class: "status-row" },
    h("div", { class: `banner ${lv.cls}` }, h("div", { class: "banner-icon", text: lv.icon }),
      h("div", {}, h("strong", { text: lv.title }), h("span", { class: "muted", text: lv.text }))),
    h("dl", { class: "kv" },
      h("dt", { text: "Window" }), h("dd", { text: `${fmt.int(d.samples)} transactions` }),
      h("dt", { text: "Features drifting" }), h("dd", { text: `${d.drifted_features.length} of ${Object.keys(d.features).length}` }),
      h("dt", { text: "Largest shift" }), h("dd", { text: d.drifted_features[0] ? `${d.drifted_features[0]} (PSI ${fmt.num(d.features[d.drifted_features[0]].psi, 2)})` : "—" })),
  ));

  const color = { stable: "--mark-muted", moderate: "--warning", major: "--critical" };
  const rows = Object.entries(d.features).map(([name, v]) => ({ name: name === "model_score" ? "Model score" : name === "log_amount" ? "Amount (log)" : name, ...v }))
    .sort((a, b) => b.psi - a.psi).slice(0, 15);
  chartOrTable($("#drift-chart"), $("#drift-controls"), (el) => {
    hBarChart(el, rows.map((r) => ({ label: r.name, value: r.psi, valueText: fmt.num(r.psi, 3), color: color[r.level], extra: LEVEL[r.level].title })), {
      format: (v) => fmt.num(v, 2), refLines: [{ value: 0.1, label: "Moderate" }, { value: 0.25, label: "Major" }], ariaLabel: "PSI by feature",
    });
  }, () => dataTable([
    { key: "name", label: "Feature" },
    { key: "psi", label: "PSI", numeric: true, format: (v) => fmt.num(v, 3) },
    { key: "level", label: "Level", format: (v) => LEVEL[v].title },
  ], rows));
}

// ================================================================ MODEL
function renderModel(m) {
  const t = m.test, opt = t.cost_optimal, none = t.baseline_flag_nothing, def = t.default_0_5;
  const saving = 1 - opt.business_cost / none.business_cost;
  $("#model-tiles").replaceChildren(
    tile("Test PR-AUC", fmt.num(t.pr_auc, 3), `ROC-AUC ${fmt.num(t.roc_auc, 3)}`),
    tile("Fraud caught (recall)", fmt.pct(opt.recall), `${opt.tp} of ${opt.tp + opt.fn} test frauds`),
    tile("Flags that are fraud", fmt.pct(opt.precision), `${opt.fp} false alarms in ${fmt.int(opt.tp + opt.fp + opt.fn + opt.tn)} transactions`),
    tile("Cost saved vs. no model", fmt.pct(saving, 0), `${fmt.money(none.business_cost - opt.business_cost)} on the test set`),
  );

  const points = [
    { name: "Cost-optimal threshold", m: opt },
    { name: "Default threshold 0.5", m: def },
    { name: "No model (approve all)", m: none },
  ];
  chartOrTable($("#cost-chart"), $("#cost-controls"), (el) => {
    hBarChart(el, points.map((p) => ({ label: p.name, value: p.m.business_cost, valueText: fmt.money(p.m.business_cost),
      extra: `${p.m.fn} missed frauds · ${p.m.fp} false alarms` })), { format: (v) => `$${fmt.compact(v)}`, ariaLabel: "Business cost by rule", maxLabel: 180 });
  }, () => dataTable([
    { key: "name", label: "Rule" },
    { key: (p) => p.m.business_cost, label: "Cost", numeric: true, format: (v) => fmt.money(v) },
    { key: (p) => p.m.fn, label: "Missed", numeric: true },
    { key: (p) => p.m.fp, label: "False alarms", numeric: true },
  ], points));

  const comp = Object.entries(m.comparison || {}).map(([name, c]) => ({ name, ...c }));
  $("#comparison").replaceChildren(dataTable([
    { key: "name", label: "Model", format: (v) => `${v.replaceAll("_", " ")}${v === m.model_name ? "  (selected)" : ""}` },
    { key: (r) => r.validation.pr_auc, label: "Val PR-AUC", numeric: true, format: (v) => fmt.num(v, 3) },
    { key: (r) => r.test.pr_auc, label: "Test PR-AUC", numeric: true, format: (v) => fmt.num(v, 3) },
    { key: (r) => r.test.roc_auc, label: "Test ROC-AUC", numeric: true, format: (v) => fmt.num(v, 3) },
    { key: "train_seconds", label: "Train time", numeric: true, format: (v) => `${v}s` },
  ], comp));

  $("#operating").replaceChildren(dataTable([
    { key: "name", label: "Rule" },
    { key: (p) => p.m.precision, label: "Precision", numeric: true, format: (v) => fmt.pct(v) },
    { key: (p) => p.m.recall, label: "Recall", numeric: true, format: (v) => fmt.pct(v) },
    { key: (p) => p.m.accuracy, label: "Accuracy", numeric: true, format: (v) => fmt.pct(v, 2) },
    { key: (p) => p.m.alerts_per_1000, label: "Alerts / 1k", numeric: true, format: (v) => fmt.num(v, 1) },
  ], points));

  const cm = m.cost_model, d = m.data;
  $("#model-kv").replaceChildren(...[
    ["Model", `${m.model_name} (v${m.model_version})`],
    ["Trained", fmt.date(m.trained_at)],
    ["Data", d.source],
    ["Split", `${d.split}: ${fmt.int(d.rows.train)} / ${fmt.int(d.rows.validation)} / ${fmt.int(d.rows.test)} rows`],
    ["Fraud rate", `${fmt.pct(d.fraud_rate.train, 2)} train · ${fmt.pct(d.fraud_rate.test, 2)} test`],
    ["Missed fraud costs", `the amount, at least ${fmt.money(cm.min_fraud_loss)}`],
    ["Each alert costs", `${fmt.money(cm.review_cost)} review`],
    ["A false alarm adds", `${fmt.money(cm.false_alarm_cost)} customer friction`],
  ].flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })]));
}

function tile(label, value, note) {
  return h("div", { class: "tile" }, h("div", { class: "tile-label", text: label }), h("div", { class: "tile-value", text: value }), h("div", { class: "tile-note", text: note }));
}
