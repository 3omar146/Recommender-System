// The charts of the analytics pages. Hover notes come from data-tip, lines have their own.
import { $, esc, number, percent } from "./parts.js";

export const FULL = "#7b3b86", SHORT = "#c98500";
export const NETWORKS = { rnn: ["RNN", "#7b3b86"], lstm: ["LSTM", "#c98500"], gru: ["GRU", "#0f8f7e"], transformer: ["Transformer", "#4a6fd0"] };

export const bars = (rows, { long = false, show = r => number(r.value), tip = null, most = 0, quiet = null } = {}) => {
  most = most || Math.max(...rows.map(r => r.value), 1e-9);
  return `<div class="bars${long ? " long" : ""}">${rows.map(r => `<span>${r.link ? `<a href="${esc(r.link)}">${esc(r.name)}</a>` : esc(r.name)}</span>
    <i${quiet?.(r) ? ' class="pale"' : ""} style="width:${(r.value / most * 100).toFixed(1)}%"${tip ? ` data-tip="${esc(tip(r))}"` : ""}></i><b>${show(r)}</b>`).join("")}</div>`;
};
export const figure = (name, text) => `<img class="picture" src="/figures/${name}.png" alt="${esc(text)}" loading="lazy">`;
export const key = items => `<div class="key">${items.map(([name, colour]) => `<span><i style="background:${colour}"></i>${esc(name)}</span>`).join("")}</div>`;

// light to dark for 0 to 1. Negative values get the second colour.
export const shade = v => `background:color-mix(in oklab, ${v < 0 ? "#a86f00" : "#7b3b86"} ${Math.round(Math.min(Math.abs(v), 1) * 88)}%, #f5f1f7);color:${Math.abs(v) > 0.55 ? "#fff" : "#2b2b2e"}`;

export const columns = (rows, { show, tip, floor = 0 }) => {
  const top = Math.max(...rows.map(r => r.value));
  return `<div class="columns">${rows.map(r => `<div><i style="height:${(r.value - floor) / (top - floor) * 100}%" data-tip="${esc(tip(r))}"></i><span>${esc(r.name)}${show ? `<b>${show(r)}</b>` : ""}</span></div>`).join("")}</div>`;
};

// ---------------------------------------------------------------- lines
const W = 560, H = 270, PAD = { left: 42, right: 108, top: 14, bottom: 34 };
const waiting = [];

export function lines({ series, x, show, low, high, steps = 4, dot = null }) {
  const right = series.length > 1 ? PAD.right : 20, xs = series.flatMap(s => s.points.map(p => p[0])), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = v => PAD.left + (v - x0) / (x1 - x0) * (W - PAD.left - right), Y = v => H - PAD.bottom - (v - low) / (high - low) * (H - PAD.top - PAD.bottom);
  const grid = Array.from({ length: steps + 1 }, (_, i) => low + (high - low) * i / steps);
  const ends = series.map(s => ({ s, y: Y(s.points.at(-1)[1]) })).sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 17); });         // the names on the right never overlap
  for (let i = ends.length - 1, last = H - PAD.bottom; i >= 0; i--, last -= 17) ends[i].y = Math.min(ends[i].y, last);
  const id = "lines" + Math.random().toString(36).slice(2);
  waiting.push({ id, series, x, show, X, x0, x1 });
  return `<svg class="lines" id="${id}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.map(s => `${s.name} ends at ${show(s.points.at(-1)[1])}`).join(", "))}">
    ${grid.map(v => `<line class="grid" x1="${PAD.left}" x2="${W - right}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${PAD.left - 8}" y="${Y(v) + 5}" text-anchor="end">${show(v)}</text>`).join("")}
    <text x="${PAD.left}" y="${H - 10}">${x} ${x0}</text><text x="${W - right}" y="${H - 10}" text-anchor="end">${x1}</text>
    ${series.map(s => `<polyline points="${s.points.map(([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join(" ")}" stroke="${s.colour}"/>`).join("")}
    ${series.length > 1 ? ends.map(({ s, y }) => `<circle cx="${W - right + 12}" cy="${y}" r="4.5" fill="${s.colour}"/><text class="end" x="${W - right + 21}" y="${y + 5}">${esc(s.name)}</text>`).join("") : ""}
    ${dot ? `<circle cx="${X(dot[0])}" cy="${Y(dot[1])}" r="6" fill="${series[0].colour}" stroke="#fff" stroke-width="2"/><text class="end" x="${X(dot[0])}" y="${Y(dot[1]) + 24}" text-anchor="middle">${esc(dot[2])}</text>` : ""}
    <line class="cross" y1="${PAD.top}" y2="${H - PAD.bottom}" visibility="hidden"/></svg>`;
}

export function wireLines() {                      // call this once the page is drawn
  for (const { id, series, x, show, X, x0, x1 } of waiting.splice(0)) {
    const svg = document.getElementById(id);
    if (!svg) continue;
    const cross = $(".cross", svg), all = [...new Set(series.flatMap(s => s.points.map(p => p[0])))].sort((a, b) => a - b);
    svg.addEventListener("mousemove", e => {
      const r = svg.getBoundingClientRect(), at = (e.clientX - r.left) / r.width * W;
      const near = all.reduce((a, b) => Math.abs(X(b) - at) < Math.abs(X(a) - at) ? b : a);
      cross.setAttribute("x1", X(near)); cross.setAttribute("x2", X(near)); cross.setAttribute("visibility", "visible");
      svg.dataset.tip = `${x} ${near}: ` + series.map(s => [s.name, s.points.find(p => p[0] === near)?.[1]]).filter(p => p[1] != null)
        .sort((a, b) => b[1] - a[1]).map(([n, v]) => series.length > 1 ? `${n} ${show(v)}` : show(v)).join(", ");
    });
    svg.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); delete svg.dataset.tip; });
  }
}
