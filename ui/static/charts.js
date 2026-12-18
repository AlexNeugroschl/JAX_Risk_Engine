// Charts for the comparison page: plain SVG, no library. Every chart has a hover tooltip, a legend
// for two series or more (with direct labels for up to four), and a table beside it on the page.
// Colors are the reference palette's categorical slots, assigned in fixed order by entity, never
// by rank; status colors (pass, fail) always travel with an icon and a word.

const SVG = "http://www.w3.org/2000/svg";
const MARGIN = { top: 16, right: 120, bottom: 40, left: 64 };

export function seriesColor(index) {
  return `var(--series-${(index % 8) + 1})`;
}

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function text(parent, x, y, content, attrs = {}) {
  const node = el("text", { x, y, fill: "var(--text-secondary)", "font-size": 12, ...attrs }, parent);
  node.textContent = content;
  return node;
}

export function formatNumber(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
  return v.toLocaleString(undefined, { maximumSignificantDigits: 4 });
}

// Scales -------------------------------------------------------------------------------------------

function linear(domain, range) {
  const [d0, d1] = domain[0] === domain[1] ? [domain[0] - 1, domain[1] + 1] : domain;
  const f = (v) => range[0] + ((v - d0) / (d1 - d0)) * (range[1] - range[0]);
  f.ticks = () => niceTicks(d0, d1, 5);
  return f;
}

function logScale(domain, range) {
  let [d0, d1] = domain.map((v) => Math.log10(v));
  if (d0 === d1) { d0 -= 1; d1 += 1; }
  d0 = Math.floor(d0); d1 = Math.ceil(d1);
  const f = (v) => range[0] + ((Math.log10(v) - d0) / (d1 - d0)) * (range[1] - range[0]);
  const step = Math.max(1, Math.ceil((d1 - d0) / 6));
  f.ticks = () => { const t = []; for (let e = d0; e <= d1; e += step) t.push(10 ** e); return t; };
  return f;
}

function niceTicks(lo, hi, count) {
  const span = hi - lo, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || mag * 10;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}

function frame(container, height) {
  container.innerHTML = "";
  const width = Math.max(container.clientWidth || 640, 360);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", height, role: "img",
                          class: "chart" }, container);
  return { svg, width, height, inner: { x0: MARGIN.left, x1: width - MARGIN.right, y0: MARGIN.top,
                                         y1: height - MARGIN.bottom } };
}

function axes(svg, inner, x, y, { xLabel, yLabel, xFormat = formatNumber, yFormat = formatNumber, yBand } = {}) {
  const grid = el("g", { class: "grid" }, svg);
  for (const t of y.ticks ? y.ticks() : []) {
    const py = y(t);
    el("line", { x1: inner.x0, x2: inner.x1, y1: py, y2: py, stroke: "var(--gridline)", "stroke-width": 1 }, grid);
    text(svg, inner.x0 - 6, py + 4, yFormat(t), { "text-anchor": "end", class: "tick" });
  }
  if (yBand) for (const [label, py] of yBand) text(svg, inner.x0 - 6, py + 4, label, { "text-anchor": "end" });
  for (const t of x.ticks ? x.ticks() : []) {
    const px = x(t);
    el("line", { x1: px, x2: px, y1: inner.y1, y2: inner.y1 + 4, stroke: "var(--baseline)" }, svg);
    text(svg, px, inner.y1 + 16, xFormat(t), { "text-anchor": "middle", class: "tick" });
  }
  el("line", { x1: inner.x0, x2: inner.x1, y1: inner.y1, y2: inner.y1, stroke: "var(--baseline)" }, svg);
  if (xLabel) text(svg, (inner.x0 + inner.x1) / 2, inner.y1 + 34, xLabel, { "text-anchor": "middle" });
  if (yLabel) text(svg, 12, inner.y0 + 4, yLabel, {});
}

function legend(container, names) {
  if (names.length < 2) return;
  const box = document.createElement("div");
  box.className = "legend";
  names.forEach((name, i) => {
    const item = document.createElement("span");
    item.innerHTML = `<i style="background:${seriesColor(i)}"></i>`;
    item.append(name);
    box.appendChild(item);
  });
  container.prepend(box);
}

// Tooltip ------------------------------------------------------------------------------------------

let tip;
function tooltip(event, html) {
  if (!tip) { tip = document.createElement("div"); tip.className = "tooltip"; document.body.appendChild(tip); }
  if (html === null) { tip.style.display = "none"; return; }
  tip.innerHTML = html;
  tip.style.display = "block";
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  const left = event.clientX + pad + w > window.innerWidth ? event.clientX - w - pad : event.clientX + pad;
  tip.style.left = `${left + window.scrollX}px`;
  tip.style.top = `${Math.max(4, event.clientY - h - pad) + window.scrollY}px`;
}

function hover(node, html) {
  node.addEventListener("mousemove", (e) => tooltip(e, html));
  node.addEventListener("mouseleave", (e) => tooltip(e, null));
}

// Line chart: x a shared axis, one line per series (exposure profiles over dates) ------------------

export function lineChart(container, { x, series, xLabel, yLabel, xFormat }) {
  const chart = frame(container, 300), { svg, inner } = chart;
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  const xs = linear([Math.min(...x), Math.max(...x)], [inner.x0, inner.x1]);
  const ys = linear([Math.min(0, ...values), Math.max(...values)], [inner.y1, inner.y0]);
  axes(svg, inner, xs, ys, { xLabel, yLabel, xFormat });
  const ends = [];
  series.forEach((s, i) => {
    const d = s.values.map((v, j) => `${j ? "L" : "M"}${xs(x[j])},${ys(v)}`).join("");
    el("path", { d, fill: "none", stroke: seriesColor(s.slot ?? i), "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    ends.push([ys(s.values[s.values.length - 1]), s.name]);
  });
  // Direct labels at the line ends for up to four series, those that would overlap left to the legend.
  if (series.length <= 4) {
    let previous = -Infinity;
    for (const [y, name] of ends.sort((a, b) => a[0] - b[0])) {
      if (y - previous >= 14) { text(svg, inner.x1 + 6, y + 4, name, { fill: "var(--text-primary)" }); previous = y; }
    }
  }
  // Crosshair and tooltip: the nearest x, every series' value there.
  const cross = el("line", { y1: inner.y0, y2: inner.y1, stroke: "var(--baseline)", visibility: "hidden" }, svg);
  const hit = el("rect", { x: inner.x0, y: inner.y0, width: inner.x1 - inner.x0, height: inner.y1 - inner.y0,
                           fill: "transparent" }, svg);
  hit.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect(), scale = chart.width / rect.width;
    const px = (e.clientX - rect.left) * scale;
    let j = 0;
    x.forEach((v, k) => { if (Math.abs(xs(v) - px) < Math.abs(xs(x[j]) - px)) j = k; });
    cross.setAttribute("x1", xs(x[j])); cross.setAttribute("x2", xs(x[j])); cross.setAttribute("visibility", "visible");
    tooltip(e, `<b>${(xFormat || formatNumber)(x[j])}</b>` + series.map((s, i) =>
      `<div><i style="background:${seriesColor(s.slot ?? i)}"></i>${s.name}: ${formatNumber(s.values[j])}</div>`).join(""));
  });
  hit.addEventListener("mouseleave", (e) => { cross.setAttribute("visibility", "hidden"); tooltip(e, null); });
  legend(container, series.map((s) => s.name));
  return svg;
}

// Horizontal bars: one bar per row (log or linear), its status icon and word beside it -----------

const STATUS = { pass: ["var(--status-good)", "✓ pass"], fail: ["var(--status-critical)", "✗ fail"],
                 unjudged: ["var(--text-secondary)", "– unjudged"] };

export function barChart(container, { rows, log = false, xLabel }) {
  const height = Math.max(120, rows.length * 22 + MARGIN.top + MARGIN.bottom);
  const chart = frame(container, height), { svg, inner } = chart;
  inner.x0 = Math.min(280, chart.width * 0.4);
  const positive = rows.map((r) => r.value).filter((v) => Number.isFinite(v) && (!log || v > 0));
  if (!positive.length) { text(svg, inner.x0, inner.y0 + 16, "No value to plot"); return svg; }
  const xs = log ? logScale([Math.min(...positive), Math.max(...positive)], [inner.x0, inner.x1])
                 : linear([0, Math.max(...positive)], [inner.x0, inner.x1]);
  const band = (inner.y1 - inner.y0) / rows.length;
  axes(svg, inner, xs, { ticks: () => [] }, { xLabel });
  rows.forEach((r, i) => {
    const y = inner.y0 + i * band + 2, h = Math.max(band - 4, 4);
    text(svg, inner.x0 - 6, y + h / 2 + 4, r.label.length > 44 ? "…" + r.label.slice(-43) : r.label,
         { "text-anchor": "end", fill: "var(--text-primary)" });
    const [color, word] = STATUS[r.status] || [seriesColor(0), ""];
    const value = Number.isFinite(r.value) && (!log || r.value > 0) ? r.value : null;
    const x1 = value === null ? inner.x0 : xs(value);
    const bar = el("rect", { x: inner.x0, y, width: Math.max(x1 - inner.x0, 2), height: h, rx: 4,
                             fill: color }, svg);
    text(svg, Math.max(x1, inner.x0) + 6, y + h / 2 + 4, `${word} ${value === null ? "—" : formatNumber(value)}`.trim(),
         { fill: "var(--text-primary)" });
    hover(bar, `<b>${r.label}</b><div>${word} ${formatNumber(r.value)}</div>${r.detail || ""}`);
  });
  return svg;
}

// Stacked horizontal bars: one row per variant, segments in categorical order (time split) --------

export function stackedBars(container, { rows, segments, xLabel }) {
  const height = Math.max(120, rows.length * 28 + MARGIN.top + MARGIN.bottom);
  const chart = frame(container, height), { svg, inner } = chart;
  inner.x0 = Math.min(200, chart.width * 0.3);
  const totals = rows.map((r) => segments.reduce((s, k) => s + (r.values[k] || 0), 0));
  const xs = linear([0, Math.max(...totals, 1e-9)], [inner.x0, inner.x1]);
  axes(svg, inner, xs, { ticks: () => [] }, { xLabel });
  const band = (inner.y1 - inner.y0) / rows.length;
  rows.forEach((r, i) => {
    const y = inner.y0 + i * band + 3, h = Math.max(band - 6, 4);
    text(svg, inner.x0 - 6, y + h / 2 + 4, r.label, { "text-anchor": "end", fill: "var(--text-primary)" });
    let at = 0;
    segments.forEach((k, s) => {
      const v = r.values[k] || 0;
      if (v <= 0) return;
      const x0 = xs(at), x1 = xs(at + v);
      const rect = el("rect", { x: x0, y, width: Math.max(x1 - x0 - 2, 1), height: h, rx: 2, fill: seriesColor(s) }, svg);
      hover(rect, `<b>${r.label}</b><div>${k}: ${formatNumber(v)} s</div><div>total ${formatNumber(totals[i])} s</div>`);
      at += v;
    });
    text(svg, xs(totals[i]) + 6, y + h / 2 + 4, `${formatNumber(totals[i])} s`, { fill: "var(--text-primary)" });
  });
  legend(container, segments);
  return svg;
}

// Scatter: each variant a point, speedup against error, both log scales, labeled -----------------

export function scatter(container, { points, xLabel, yLabel }) {
  const chart = frame(container, 320), { svg, inner } = chart;
  const usable = points.filter((p) => p.x > 0 && p.y > 0);
  if (!usable.length) { text(svg, inner.x0, inner.y0 + 16, "No point has both a speedup and an error to plot"); return svg; }
  const xs = logScale([Math.min(...usable.map((p) => p.x)), Math.max(...usable.map((p) => p.x))], [inner.x0, inner.x1]);
  const ys = logScale([Math.min(...usable.map((p) => p.y)), Math.max(...usable.map((p) => p.y))], [inner.y1, inner.y0]);
  axes(svg, inner, xs, ys, { xLabel, yLabel });
  usable.forEach((p) => {
    const dot = el("circle", { cx: xs(p.x), cy: ys(p.y), r: 5, fill: seriesColor(0), stroke: "var(--surface-1)",
                               "stroke-width": 2 }, svg);
    text(svg, xs(p.x) + 8, ys(p.y) - 6, p.label, { fill: "var(--text-primary)" });
    hover(dot, `<b>${p.label}</b><div>${xLabel}: ${formatNumber(p.x)}</div><div>${yLabel}: ${formatNumber(p.y)}</div>`);
  });
  return svg;
}

// Dot plot: rows of figures (VaR, ES), a dot per variant -----------------------------------------

export function dotPlot(container, { rows, names, xLabel }) {
  const height = Math.max(120, rows.length * 32 + MARGIN.top + MARGIN.bottom);
  const chart = frame(container, height), { svg, inner } = chart;
  inner.x0 = 110;
  const values = rows.flatMap((r) => names.map((n) => r.values[n])).filter(Number.isFinite);
  const lo = Math.min(...values), hi = Math.max(...values), pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.01 || 1;
  const xs = linear([lo - pad, hi + pad], [inner.x0, inner.x1]);
  axes(svg, inner, xs, { ticks: () => [] }, { xLabel });
  const band = (inner.y1 - inner.y0) / rows.length;
  rows.forEach((r, i) => {
    const y = inner.y0 + i * band + band / 2;
    text(svg, inner.x0 - 6, y + 4, r.label, { "text-anchor": "end", fill: "var(--text-primary)" });
    el("line", { x1: inner.x0, x2: inner.x1, y1: y, y2: y, stroke: "var(--gridline)" }, svg);
    names.forEach((n, j) => {
      if (!Number.isFinite(r.values[n])) return;
      const dot = el("circle", { cx: xs(r.values[n]), cy: y, r: 5, fill: seriesColor(j), stroke: "var(--surface-1)",
                                 "stroke-width": 2 }, svg);
      hover(dot, `<b>${r.label}</b><div><i style="background:${seriesColor(j)}"></i>${n}: ${formatNumber(r.values[n])}</div>`);
    });
  });
  legend(container, names);
  return svg;
}
