// The comparison page: a client of the API (`ui.app`), doing nothing the API cannot. Views by hash:
// #new (build a comparison), #comparisons (the list), #comparison/<id> (one, live until done).
import { barChart, dotPlot, formatNumber, lineChart, scatter, stackedBars } from "./charts.js";

const $ = (id) => document.getElementById(id);
const escape = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = response.headers.get("content-type")?.includes("json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = typeof body === "object" ? body.detail : body;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail, null, 1));
  }
  return body;
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body ?? {}) });

function download(name, text, type = "application/json") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

const csv = (rows) => rows.map((r) => r.map((v) => {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}).join(",")).join("\n");

// --- the new comparison: one state, the form and the JSON two views of it -------------------------

const state = { request: null, variants: [], earlier: [], formats: {} };
const PRESETS = [
  ["CPU float64", "jax", "cpu", "float64"], ["CPU float32", "jax", "cpu", "float32"],
  ["GPU float32", "jax", "gpu", "float32"], ["GPU bfloat16", "jax", "gpu", "bfloat16"],
  ["GPU FP8", "jax", "gpu", "float8_e4m3fn"], ["TPU bfloat16", "jax", "tpu", "bfloat16"], ["ORE", "ore", "default", "float64"],
];

function variantName(v) {
  return v.engine === "ore" ? "ore" : `${v.backend === "default" ? "local" : v.backend}:${v.format}`;
}

function comparisonBody() {
  const variants = {};
  for (const v of state.variants) {
    const spec = { engine: v.engine, backend: v.backend };
    if (v.engine !== "ore" && v.format !== "float64") spec.precision = v.format === "custom" ? v.precision : state.formats[v.format];
    variants[v.name] = spec;
  }
  const ticked = state.variants.filter((v) => v.oracle).map((v) => v.name);
  const body = { request: state.request, variants, repeats: +$("repeats").value,
                 tolerance: { rtol: +$("rtol").value, atol: +$("atol").value, sampling_sigmas: +$("sigmas").value },
                 keep: $("keep").checked };
  if (ticked.length || state.earlier.length) body.oracles = [...ticked, ...state.earlier];
  return body;
}

function render() {
  const tbody = $("variants").querySelector("tbody");
  tbody.innerHTML = "";
  state.variants.forEach((v, i) => {
    const tr = document.createElement("tr");
    const formats = [...Object.keys(state.formats), ...(v.format === "custom" ? ["custom"] : [])]
      .map((f) => `<option ${f === v.format ? "selected" : ""}>${f}</option>`).join("");
    tr.innerHTML = `<td><input value="${escape(v.name)}" data-k="name" size="16"></td>
      <td><select data-k="engine"><option ${v.engine === "jax" ? "selected" : ""}>jax</option><option ${v.engine === "ore" ? "selected" : ""}>ore</option></select></td>
      <td><select data-k="backend" ${v.engine === "ore" ? "disabled" : ""}>${["default", "cpu", "gpu", "tpu"].map((b) => `<option ${b === v.backend ? "selected" : ""}>${b}</option>`).join("")}</select></td>
      <td><select data-k="format" ${v.engine === "ore" ? "disabled" : ""}>${formats}</select></td>
      <td><input type="checkbox" data-k="oracle" ${v.oracle ? "checked" : ""}></td>
      <td><button type="button" data-remove>Remove</button></td>`;
    tr.querySelectorAll("[data-k]").forEach((input) => input.addEventListener("change", () => {
      const k = input.dataset.k, before = variantName(v);
      v[k] = input.type === "checkbox" ? input.checked : input.value;
      if (k !== "name" && k !== "oracle" && v.name === before) v.name = variantName(v);
      render();
    }));
    tr.querySelector("[data-remove]").addEventListener("click", () => { state.variants.splice(i, 1); render(); });
    tbody.appendChild(tr);
  });
  $("earlier-list").innerHTML = state.earlier.map((e, i) =>
    `<li>${escape(e.name)}: <code>${escape(e.run_id)}</code> <button type="button" data-earlier="${i}">Remove</button></li>`).join("");
  $("earlier-list").querySelectorAll("[data-earlier]").forEach((b) =>
    b.addEventListener("click", () => { state.earlier.splice(+b.dataset.earlier, 1); render(); }));
  $("json").value = JSON.stringify(comparisonBody(), null, 1);
  $("json-error").textContent = "";
  summarize();
}

function summarize() {
  const r = state.request;
  if (!r) { $("portfolio-summary").textContent = "No portfolio loaded."; return; }
  const types = {};
  for (const t of r.portfolio || []) types[t.trade_type] = (types[t.trade_type] || 0) + 1;
  $("portfolio-summary").textContent = `${(r.portfolio || []).length} trades (${Object.entries(types).map(([k, n]) => `${n} ${k}`).join(", ")}), ` +
    `analytics ${r.analytics.join(", ")}, as of ${r.market.asof}, currencies ${Object.keys(r.market.currencies || {}).join(", ")}.`;
}

function applyJson() {
  try {
    const body = JSON.parse($("json").value);
    state.request = body.request;
    const oracles = body.oracles || [];
    state.earlier = oracles.filter((o) => typeof o === "object");
    state.variants = Object.entries(body.variants || {}).map(([name, spec]) => ({
      name, engine: spec.engine || "jax", backend: spec.backend || "default", oracle: oracles.includes(name), precision: spec.precision,
      format: Object.keys(state.formats).find((f) => JSON.stringify(state.formats[f]) === JSON.stringify(spec.precision)) ||
              (spec.precision ? "custom" : "float64"),
    }));
    $("repeats").value = body.repeats ?? 0;
    $("rtol").value = body.tolerance?.rtol ?? 1e-4; $("atol").value = body.tolerance?.atol ?? 1e-8;
    $("sigmas").value = body.tolerance?.sampling_sigmas ?? 4; $("keep").checked = !!body.keep;
    render();
  } catch (error) { $("json-error").textContent = `Not applied: ${error.message}`; }
}

async function initNew() {
  state.formats = await api("/precision/formats");
  const portfolios = await api("/portfolios").catch(() => []);
  $("portfolio-select").innerHTML = `<option value="">Choose a saved portfolio…</option>` + portfolios.map((p) =>
    `<option value="${escape(p.id)}">${escape(p.id)} · ${p.trades} trades · ${p.analytics.join(", ")}</option>`).join("");
  $("presets").innerHTML = PRESETS.map(([label], i) => `<button type="button" data-preset="${i}">+ ${label}</button>`).join("");
  $("presets").querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    const [, engine, backend, format] = PRESETS[+b.dataset.preset];
    const v = { engine, backend, format, oracle: engine === "ore" };
    v.name = variantName(v);
    state.variants.push(v);
    render();
  }));
  if (!state.variants.length) {
    state.variants.push({ name: "local:float64", engine: "jax", backend: "default", format: "float64", oracle: false });
    state.variants.push({ name: "local:float32", engine: "jax", backend: "default", format: "float32", oracle: false });
  }
  for (const pending of JSON.parse(localStorage.getItem("earlier-oracles") || "[]")) {
    if (!state.earlier.some((e) => e.run_id === pending.run_id)) state.earlier.push(pending);
  }
  localStorage.removeItem("earlier-oracles");
  render();
}

$("portfolio-load").addEventListener("click", async () => {
  const id = $("portfolio-select").value;
  if (!id) return;
  $("portfolio-summary").textContent = "Loading…";
  try { state.request = await api(`/portfolios/${id}`); render(); }
  catch (error) { $("portfolio-summary").textContent = `Could not load it: ${error.message}`; }
});

$("generate-run").addEventListener("click", async () => {
  const mix = Object.fromEntries(["swap", "european", "bermudan", "american"].map((k) => [k, +$(`gen-${k}`).value]).filter(([, n]) => n > 0));
  const analytics = [...$("gen-analytics").querySelectorAll("input:checked")].map((c) => c.value);
  $("portfolio-summary").textContent = "Generating…";
  try {
    const built = await post("/portfolios/generate", { mix, analytics, seed: +$("gen-seed").value, state: $("gen-state").value,
      samples: +$("gen-samples").value, currencies: $("gen-currencies").value.split(",").map((s) => s.trim()).filter(Boolean) });
    state.request = built.requests[0];
    render();
    if (built.requests.length > 1) $("portfolio-summary").textContent += ` (first of ${built.requests.length} counterparties)`;
  } catch (error) { $("portfolio-summary").textContent = `The generator refused: ${error.message}`; }
});

for (const id of ["repeats", "rtol", "atol", "sigmas", "keep"]) $(id).addEventListener("change", render);
$("earlier-add").addEventListener("click", () => {
  const name = $("earlier-name").value.trim(), run_id = $("earlier-id").value.trim();
  if (name && run_id) { state.earlier.push({ name, run_id }); $("earlier-name").value = $("earlier-id").value = ""; render(); }
});
$("json-apply").addEventListener("click", applyJson);
$("json-download").addEventListener("click", () => download("comparison-request.json", $("json").value));
$("submit").addEventListener("click", async () => {
  $("submit-error").textContent = "";
  try {
    if (!state.request) throw new Error("load or generate a portfolio first");
    const { comparison_id } = await post("/comparisons", JSON.parse($("json").value));
    location.hash = `#comparison/${comparison_id}`;
  } catch (error) { $("submit-error").textContent = error.message; }
});

// --- the list ----------------------------------------------------------------------------------

async function initList() {
  const rows = await api("/comparisons");
  $("comparison-list").querySelector("tbody").innerHTML = rows.map((c) => `<tr>
    <td><a href="#comparison/${c.comparison_id}">${c.comparison_id}</a></td><td class="status-${c.status === "done" ? "done" : "running"}">${c.status}</td>
    <td>${time(c.submitted_at)}</td><td>${time(c.finished_at)}</td></tr>`).join("") || `<tr><td colspan="4" class="muted">None yet.</td></tr>`;
}

const time = (seconds) => seconds ? new Date(seconds * 1000).toLocaleString() : "—";

// --- one comparison ----------------------------------------------------------------------------

let watching = null;

async function initComparison(id) {
  watching = id;
  $("comparison-title").textContent = `Comparison ${id}`;
  $("results").innerHTML = "";
  $("cancel").onclick = async () => { await post(`/comparisons/${id}/cancel`); poll(id); };
  $("retry").onclick = async () => {
    try { await post(`/comparisons/${id}/retry`); poll(id); } catch (error) { alert(error.message); }
  };
  poll(id);
}

async function poll(id) {
  let status = await api(`/comparisons/${id}`);
  while (watching === id) {
    showRuns(status);
    if (status.status === "done") { await showResult(status); return; }
    status = await api(`/comparisons/${id}?wait=10`);
  }
}

function showRuns(status) {
  const result = status.result;
  const timing = {};
  for (const [name, v] of Object.entries(result?.variants || {})) for (const r of v.runs) timing[r.run_id] = r;
  const done = status.runs.filter((r) => r.status === "done").length;
  $("comparison-status").textContent = `${status.status}: ${done} of ${status.runs.length} runs done · submitted ${time(status.submitted_at)}` +
    (status.finished_at ? ` · finished ${time(status.finished_at)}` : "");
  $("runs").querySelector("tbody").innerHTML = status.runs.map((r) => {
    const t = timing[r.run_id] || {};
    return `<tr><td>${escape(r.variant)}</td><td>${r.repeat === 0 ? "first" : `warm ${r.repeat}`}</td><td>${escape(r.host || "local")}</td>
      <td class="status-${r.status}" title="${escape(r.error || "")}">${r.status}</td>
      <td class="number">${formatNumber(t.run_seconds)}</td><td class="number">${formatNumber(t.compile_seconds)}</td>
      <td class="number">${formatNumber(t.queue_seconds)}</td>
      <td>${r.local_id ? `<a href="/runs/${r.local_id}" target="_blank" rel="noopener"><code>${r.local_id.slice(0, 8)}</code></a>` : "—"}</td>
      <td>${r.status === "done" && r.local_id ? `<button type="button" data-oracle="${r.local_id}" data-name="${escape(r.variant)}-earlier">Use as oracle</button>` : ""}</td></tr>`;
  }).join("");
  $("runs").querySelectorAll("[data-oracle]").forEach((b) => b.addEventListener("click", () => {
    const pending = JSON.parse(localStorage.getItem("earlier-oracles") || "[]");
    pending.push({ name: b.dataset.name, run_id: b.dataset.oracle });
    localStorage.setItem("earlier-oracles", JSON.stringify(pending));
    b.textContent = "Added to the next comparison";
  }));
}

async function showResult(status) {
  const doc = status.result, id = status.comparison_id;
  $("problems").innerHTML = (doc.problems.length
    ? `<div class="problems"><b>Problems (${doc.problems.length})</b><ul>${doc.problems.map((p) => `<li>${escape(p)}</li>`).join("")}</ul></div>`
    : `<p class="pass">✓ No problems: every run finished, every judged figure within tolerance, every format native.</p>`) +
    (doc.warnings?.length ? `<details><summary>The results' own warnings (${doc.warnings.length})</summary><ul>${
      doc.warnings.map((w) => `<li><b>${w.variants.map(escape).join(", ")}</b>: ${escape(w.text)}</li>`).join("")}</ul></details>` : "");
  const results = $("results");
  results.innerHTML = "";
  const names = Object.keys(doc.variants);
  const charts = {};

  // Accuracy and speed against each oracle.
  const accuracyCard = card(results, "Accuracy against each oracle");
  accuracyCard.insertAdjacentHTML("beforeend", `<div class="table-scroll"><table class="data"><thead><tr><th>Variant</th><th>Oracle</th><th>Verdict</th>
    <th>Judged</th><th>Unjudged</th><th>Worst relative error</th><th>Worst standard errors</th><th>P&amp;L attribution</th><th>Speedup</th></tr></thead><tbody>${
    doc.accuracy.map((a) => {
      const s = doc.speedups.find((x) => x.candidate === a.candidate && x.oracle === a.oracle);
      const verdict = a.passes === null ? "– unjudged" : a.passes ? `<span class="pass">✓ pass</span>` : `<span class="fail">✗ fail</span>`;
      const pla = a.attribution ? (a.attribution.green ? "green" : "not green") + ` (ρ ${formatNumber(a.attribution.spearman)}, KS ${formatNumber(a.attribution.kolmogorov_smirnov)})` : "—";
      return `<tr><td>${escape(a.candidate)}</td><td>${escape(a.oracle)}</td><td>${verdict}</td><td class="number">${a.judged}</td>
        <td class="number">${a.unjudged}</td><td class="number">${formatNumber(a.worst_relative_error)}</td>
        <td class="number">${formatNumber(a.worst_sigmas)}</td><td>${pla}</td><td class="number">${formatNumber(s?.speedup)}</td></tr>`;
    }).join("")}</tbody></table></div>`);

  if (doc.oracles.length) {
    const block = chartBlock(results, "Speed against accuracy", `oracle-scatter`);
    const select = oracleSelect(block, doc.oracles);
    const draw = () => {
      const oracle = select.value;
      charts.scatter = scatter(block.querySelector(".plot"), { xLabel: `speedup over ${oracle}`, yLabel: "worst relative error",
        points: doc.accuracy.filter((a) => a.oracle === oracle).map((a) => ({ label: a.candidate,
          x: doc.speedups.find((s) => s.candidate === a.candidate && s.oracle === oracle)?.speedup,
          y: a.worst_relative_error })) });
    };
    select.addEventListener("change", draw); draw();
  }

  // Time per variant, as each host's worker measured the first run.
  const timeBlock = chartBlock(results, "Time of each variant's first run (its host's worker; waiting in the queue left out)", "time");
  const rows = names.map((n) => {
    const first = doc.variants[n].runs.find((r) => r.repeat === 0) || {};
    const compile = first.compile_seconds || 0, run = first.run_seconds || 0;
    return { label: n, values: { compiling: compile, "the rest of the run": Math.max(run - compile, 0) } };
  });
  charts.time = stackedBars(timeBlock.querySelector(".plot"), { rows, segments: ["compiling", "the rest of the run"], xLabel: "seconds" });
  timeBlock.insertAdjacentHTML("beforeend", table(["Variant", "Devices", "Products", "First run s", "Warm median s", "Warm runs", "First compile s"],
    names.map((n) => { const v = doc.variants[n]; return [n, (v.devices || []).join(", ") || "—",
      Object.entries(v.products || {}).map(([k, w]) => `${k} ${w}`).join(", ") || "—", formatNumber(v.timing.first_seconds),
      formatNumber(v.timing.warm_median_seconds), v.timing.warm_runs, formatNumber(v.timing.first_compile_seconds)]; })));

  // Each figure of one pair.
  if (doc.accuracy.length) {
    const block = chartBlock(results, "Each figure of one variant against one oracle", "figures");
    const select = document.createElement("select");
    select.innerHTML = doc.accuracy.map((a, i) => `<option value="${i}">${escape(a.candidate)} against ${escape(a.oracle)}</option>`).join("");
    block.querySelector(".controls").appendChild(select);
    const tableHost = document.createElement("div");
    block.appendChild(tableHost);
    const draw = () => {
      const a = doc.accuracy[+select.value];
      const figures = Object.entries(a.figures);
      const ranked = figures.slice().sort(([, x], [, y]) => (y.sigmas ?? y.relative_error ?? -1) - (x.sigmas ?? x.relative_error ?? -1));
      charts.figures = barChart(block.querySelector(".plot"), { log: true, xLabel: "relative error (exact) or standard errors (sampling), the worst 30",
        rows: ranked.slice(0, 30).map(([name, f]) => ({ label: name, value: f.reading === "sampling" && f.sigmas !== null ? f.sigmas : f.relative_error,
          status: f.passes === null ? "unjudged" : f.passes ? "pass" : "fail",
          detail: `<div>${f.reading} reading</div>${f.note ? `<div>${escape(f.note)}</div>` : ""}` })) });
      tableHost.innerHTML = `<div class="table-scroll">${table(["Figure", "Reading", "Verdict", "Largest difference", "Relative", "Standard errors", "Note"],
        figures.map(([name, f]) => [name, f.reading, f.passes === null ? "– unjudged" : f.passes ? "✓ pass" : "✗ fail",
          formatNumber(f.max_abs_error), formatNumber(f.relative_error), formatNumber(f.sigmas), f.note || ""]))}</div>`;
    };
    select.addEventListener("change", draw); draw();
  }

  // Exposure and market risk, from each variant's first run.
  const firsts = await Promise.all(names.map(async (n) => {
    const run = doc.variants[n].runs.find((r) => r.repeat === 0 && r.status === "done");
    return run?.local_id ? [n, (await api(`/runs/${run.local_id}`)).result] : [n, null];
  }));
  const exposed = firsts.filter(([, r]) => r?.exposure);
  if (exposed.length) {
    const block = chartBlock(results, "Netting set EPE over the simulation dates", "epe");
    const dates = exposed[0][1].exposure.dates;
    const x = [0, ...dates.map((d) => (Date.parse(d) - Date.parse(exposed[0][1].asof)) / (365 * 864e5))];
    charts.epe = lineChart(block.querySelector(".plot"), { x, xLabel: "years from the as-of date", yLabel: "EPE",
      series: exposed.map(([n, r]) => ({ name: n, slot: names.indexOf(n), values: r.exposure.netting_set.epe })) });
    block.insertAdjacentHTML("beforeend", `<div class="table-scroll">${table(["Years", ...exposed.map(([n]) => n)],
      x.map((t, j) => [formatNumber(t), ...exposed.map(([, r]) => formatNumber(r.exposure.netting_set.epe[j]))]))}</div>`);
  }
  const risky = firsts.filter(([, r]) => r?.market_risk);
  if (risky.length) {
    const block = chartBlock(results, "VaR and ES", "risk");
    const keys = Object.keys(risky[0][1].market_risk.risk).filter((k) => /^(VaR|ES)_[0-9.]+$/.test(k));
    const figuresRows = keys.map((k) => ({ label: k, values: Object.fromEntries(risky.map(([n, r]) => [n, r.market_risk.risk[k]])) }));
    charts.risk = dotPlot(block.querySelector(".plot"), { rows: figuresRows, names: risky.map(([n]) => n), xLabel: `loss (${risky[0][1].base_currency})` });
    block.insertAdjacentHTML("beforeend", table(["Figure", ...risky.map(([n]) => n)], figuresRows.map((r) => [r.label, ...risky.map(([n]) => formatNumber(r.values[n]))])));
  }

  // Exports.
  $("exports").innerHTML = "";
  const exportButton = (label, action) => { const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.onclick = action; $("exports").appendChild(b); };
  exportButton("Comparison (JSON)", () => download(`comparison-${id}.json`, JSON.stringify(status, null, 1)));
  exportButton("Request sent (JSON)", async () => download(`comparison-${id}-request.json`, await (await fetch(`/comparisons/${id}/request`)).text()));
  exportButton("Figures (CSV)", () => download(`comparison-${id}-figures.csv`, csv([["candidate", "oracle", "figure", "reading", "passes", "max_abs_error", "relative_error", "sigmas", "note"],
    ...doc.accuracy.flatMap((a) => Object.entries(a.figures).map(([n, f]) => [a.candidate, a.oracle, n, f.reading, f.passes, f.max_abs_error, f.relative_error, f.sigmas, f.note]))]), "text/csv"));
  exportButton("Timing (CSV)", () => download(`comparison-${id}-timing.csv`, csv([["variant", "repeat", "host", "status", "run_seconds", "compile_seconds", "queue_seconds", "compiles", "worker"],
    ...names.flatMap((n) => doc.variants[n].runs.map((r) => [n, r.repeat, r.host, r.status, r.run_seconds, r.compile_seconds, r.queue_seconds, r.compiles, r.worker]))]), "text/csv"));
  for (const [name, svg] of Object.entries(charts)) if (svg) exportButton(`Chart: ${name} (SVG)`, () => download(`comparison-${id}-${name}.svg`, svgText(svg), "image/svg+xml"));
  exportButton("Report (HTML)", () => download(`comparison-${id}-report.html`, report(status, charts), "text/html"));
}

function card(parent, title) {
  const node = document.createElement("div");
  node.className = "card";
  node.innerHTML = `<h2>${escape(title)}</h2>`;
  parent.appendChild(node);
  return node;
}

function chartBlock(parent, title, key) {
  const node = card(parent, title);
  node.insertAdjacentHTML("beforeend", `<div class="chart-block"><div class="controls"></div><div class="plot" data-chart="${key}"></div></div>`);
  return node.querySelector(".chart-block");
}

function oracleSelect(block, oracles) {
  const select = document.createElement("select");
  select.innerHTML = oracles.map((o) => `<option>${escape(o)}</option>`).join("");
  block.querySelector(".controls").append("Oracle ", select);
  return select;
}

function table(head, rows) {
  return `<table class="data"><thead><tr>${head.map((h) => `<th>${escape(h)}</th>`).join("")}</tr></thead><tbody>${
    rows.map((r) => `<tr>${r.map((v) => `<td>${escape(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

// A chart's SVG with the page's colors resolved, so it stands alone.
function svgText(svg) {
  const copy = svg.cloneNode(true), style = getComputedStyle(document.body);
  copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  copy.style.background = style.getPropertyValue("--surface-1");
  const source = new XMLSerializer().serializeToString(copy);
  return source.replace(/var\((--[a-z0-9-]+)\)/g, (_, name) => style.getPropertyValue(name).trim());
}

function report(status, charts) {
  const doc = status.result;
  const sections = [...document.querySelectorAll("#results .card")].map((c) => {
    const clone = c.cloneNode(true);
    clone.querySelectorAll("select, button").forEach((n) => n.remove());
    clone.querySelectorAll("svg").forEach((svg, i) => { svg.outerHTML = svgText(c.querySelectorAll("svg")[i]); });
    return clone.outerHTML;
  }).join("\n");
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><title>Comparison ${status.comparison_id}</title>
<style>body{font:14px system-ui,sans-serif;max-width:1100px;margin:24px auto;color:#191919}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #e7e7e7;padding:4px 8px;text-align:left}.problems{border-left:4px solid #f18a59;padding:8px 12px}
.legend i{display:inline-block;width:10px;height:10px;margin-right:6px}.legend{display:flex;gap:16px;font-size:12px}</style></head><body>
<h1>Comparison ${status.comparison_id}</h1><p>Finished ${time(status.finished_at)}. Oracles: ${doc.oracles.map(escape).join(", ")}.
Tolerance: rtol ${doc.tolerance.rtol}, atol ${doc.tolerance.atol}, ${doc.tolerance.sampling_sigmas} standard errors.</p>
${doc.problems.length ? `<div class="problems"><b>Problems</b><ul>${doc.problems.map((p) => `<li>${escape(p)}</li>`).join("")}</ul></div>` : "<p>No problems.</p>"}
${sections}</body></html>`;
}

// --- routing -----------------------------------------------------------------------------------

async function route() {
  watching = null;
  const [view, id] = (location.hash.slice(1) || "new").split("/");
  for (const name of ["new", "comparisons", "comparison"]) $(`view-${name}`).hidden = name !== view;
  try {
    if (view === "new") await initNew();
    else if (view === "comparisons") await initList();
    else if (view === "comparison") await initComparison(id);
  } catch (error) {
    $(`view-${view}`).insertAdjacentHTML("afterbegin", `<p class="error">${escape(error.message)}</p>`);
  }
}

window.addEventListener("hashchange", route);
api("/health").then((h) => { $("health").textContent = h.worker.serving ? "worker serving" : (h.worker.error || "no worker yet"); })
  .catch(() => { $("health").textContent = "API not reachable"; });
route();
