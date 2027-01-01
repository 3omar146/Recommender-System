// The analytics pages: what the store knows about the shopper, how a search works, and how good the models are.
import { $, ask, esc, joined, link, number, percent, photo, rupees, several, when } from "./parts.js";
import { FULL, bars, columns, figure, shade } from "./charts.js";
import * as nlp from "./nlp.js";

const TABS = [["", "Overview"], ["/text", "Reading text"], ["/models", "The models"], ["/results", "Model results"], ["/search", "Inside a search"],
  ["/themes", "Themes and clusters"], ["/shopping", "Your shopping"], ["/catalogue", "The catalogue"]];

async function shopping() {
  const s = await ask("analytics/shopper");
  if (!s.search_count && !s.order_count) return `<div class="empty"><h2>Nothing here yet</h2><p>Search for a few things and complete an order. Then come back to see how the home page uses them.</p><a class="big" href="/">Go to the home page</a></div>`;
  const interests = s.interests.map(g => `<div class="interest${g.shelf ? "" : " off"}"><header><b>${joined(g.searches.map(x => x.text))}</b><span>${percent(g.weight)}${g.shelf ? `, shelf ${g.shelf}` : ", no shelf"}</span></header>
    <div class="track"><i style="width:${Math.max(g.weight * 100, 1)}%"></i></div>
    <ul>${g.searches.map(x => `<li data-tip="${esc(`Searched ${several(x.count, "time")}, last ${when(x.last)}. Weight ${x.weight.toFixed(2)}`)}">${esc(x.text)}${x.count > 1 ? ` ×${x.count}` : ""}<button data-do="forget" data-text="${esc(x.text)}" aria-label="Forget ${esc(x.text)}">×</button></li>`).join("")}</ul></div>`).join("");
  return `<div class="figures"><div><b>${number(s.search_count)}</b><span>searches saved</span></div><div><b>${number(s.order_count)}</b><span>${s.order_count === 1 ? "order" : "orders"}</span></div>
      <div><b>${number(s.item_count)}</b><span>items bought</span></div><div><b>${rupees(s.spent)}</b><span>spent</span></div></div>
    <div class="two"><section class="part"><h2>What your searches say you want</h2><p>Searches that mean the same thing are grouped. Newer and repeated ones count more. The top ${s.shelves} groups get a shelf on the home page, and your newest search always gets one.</p>${interests || `<p>No searches yet.</p>`}</section>
      <div><section class="part"><h2>What your orders say you like</h2><p>A higher share gets more places on the orders shelf. Newer orders and bigger amounts count more.</p>${s.bought.length
        ? bars(s.bought.map(p => ({ name: p.name, value: p.weight, link: `/product/${p.id}` })), { long: true, show: r => percent(r.value) }) : `<p>No orders yet.</p>`}</section>
      ${s.departments.length ? `<section class="part"><h2>Spending by department</h2><p></p>${bars(s.departments.map(d => ({ name: d.name, value: d.spent })), { show: r => rupees(r.value) })}</section>` : ""}</div></div>
    <section class="part"><h2>Start over</h2><p>This removes the saved searches and orders from this computer. The cart stays.</p><button class="plain" data-do="sure">Clear my searches and orders</button></section>`;
}

async function inside(url, store) {
  const text = url.searchParams.get("q") || store.searches[0] || "green tea", s = await ask("analytics/search", { text });
  const ours = s.models.filter(m => m.ours).map(m => m.name);
  return `<form class="ask" data-ask="/analytics/search"><input name="q" value="${esc(text)}" maxlength="200" aria-label="Search to look inside"><button class="big">Look inside</button></form>
    ${s.known ? "" : `<p class="warn">None of these words are in our products, so this is only a guess.</p>`}
    <section class="part"><h2>1. Where to look</h2><p>SBERT turns the search into a vector and finds the 2 nearest themes. We only look in the clusters those themes belong to.</p>
      <div class="how"><span>Nearest themes <b>${s.themes.map(esc).join(" and ")}</b></span><span>${s.clusters.length === 1 ? "Cluster" : "Clusters"} <b>${s.clusters.map(esc).join(" and ")}</b></span><span>Products left <b>${number(s.checked)}</b> of ${number(s.all)}</span></div></section>
    <section class="part"><h2>2. Every model gives a score</h2><p>From 0 to 1 for each product. The final score is ${Math.round(s.w * 100)}% the average of the models we trained (${ours.map(esc).join(", ")}) and ${Math.round((1 - s.w) * 100)}% the average of SBERT and TF-IDF.</p>
      <div class="scroll"><table class="heat"><thead><tr><th>Top 10</th><th class="n">Final</th>${s.models.map(m => `<th class="n">${esc(m.name)}</th>`).join("")}</tr></thead>
      <tbody>${s.products.map(p => `<tr><td><a href="/product/${p.id}">${esc(p.name)}</a></td><td class="n total" style="${shade(p.score)}">${p.score.toFixed(2)}</td>${p.models.map(v => `<td class="n" style="${shade(v)}">${v.toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>
    <section class="part"><h2>What each model would pick alone</h2><p>Same search, every product in the store, one model at a time.</p>
      <div class="alone">${s.models.map((m, i) => `<div><h3>${esc(m.name)}</h3><ol>${s.alone[i].map(p => `<li>${photo(p)}<a href="/product/${p.id}">${esc(p.name)}</a></li>`).join("")}</ol></div>`).join("")}</div></section>`;
}

async function themes(url) {
  const t = await ask("analytics/themes"), clusters = new Map();
  t.themes.forEach(x => clusters.set(x.cluster, [...(clusters.get(x.cluster) || []), x]));
  const list = [...clusters.entries()].sort((a, b) => a[0] - b[0]), chosen = Number(url.searchParams.get("cluster")) || list[0][0], inside = clusters.get(chosen) || list[0][1];
  const html = `<div class="title"><div><p>K-Means grouped the products into ${t.themes.length} themes by their SBERT vectors. Similar themes were then joined into ${clusters.size} clusters.</p></div>
      <label class="pick">Show a cluster<select data-param="cluster">${list.map(([c, x]) => `<option value="${c}"${c === chosen ? " selected" : ""}>${c}. ${esc(x[0].cluster_name)}</option>`).join("")}</select></label></div>
    <div class="two"><section class="part"><h2>Map of the products</h2><p>Each dot is a product. Close dots have similar descriptions.</p><div class="key"><span><i style="background:${FULL}"></i>${esc(inside[0].cluster_name)}</span><span><i style="background:#cfc6d3"></i>Other clusters</span></div>
      <div class="map"><canvas aria-label="Map of the products, with the chosen cluster highlighted"></canvas></div></section>
      <section class="part"><h2>Themes in this cluster</h2><p>Named after their most typical words.</p><div class="scroll"><table><thead><tr><th>Theme</th><th class="n">Train products</th><th>Typical words</th></tr></thead>
      <tbody>${inside.map(x => `<tr><td><a href="/theme/${x.id}">${esc(x.name)}</a></td><td class="n">${number(x.products)}</td><td class="quiet">${esc(x.words)}</td></tr>`).join("")}</tbody></table></div></section></div>
    ${t.figures.includes("dendrogram") ? `<section class="part"><h2>How themes join into clusters</h2><p>The lower two themes meet, the more alike they are.</p>${figure("dendrogram", "Tree that shows how the 30 themes join into 8 clusters")}</section>` : ""}`;
  return [html, () => drawMap(t.points, new Set(inside.map(x => x.id)), new Map(t.themes.map(x => [x.id, x.name])))];
}

function drawMap(points, chosen, names) {
  const canvas = $(".map canvas"), tip = $("#tip"), n = points.x.length;
  const low = a => a.reduce((x, y) => Math.min(x, y)), high = a => a.reduce((x, y) => Math.max(x, y));
  const [x0, x1, y0, y1] = [low(points.x), high(points.x), low(points.y), high(points.y)];
  let at = [];
  const draw = () => {
    if (!canvas.isConnected) return removeEventListener("resize", draw);
    const w = canvas.clientWidth, h = canvas.clientHeight, sharp = devicePixelRatio || 1, c = canvas.getContext("2d");
    canvas.width = w * sharp; canvas.height = h * sharp; c.scale(sharp, sharp);
    at = Array.from({ length: n }, (_, i) => [14 + (points.x[i] - x0) / (x1 - x0) * (w - 28), 14 + (y1 - points.y[i]) / (y1 - y0) * (h - 28)]);
    for (const front of [false, true]) {
      c.fillStyle = front ? FULL : "#cfc6d3"; c.globalAlpha = front ? 0.75 : 0.6;
      at.forEach(([x, y], i) => { if (chosen.has(points.theme[i]) === front) { c.beginPath(); c.arc(x, y, front ? 2.6 : 2, 0, 7); c.fill(); } });
    }
  };
  const near = e => {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = -1, d = 144;
    at.forEach(([a, b], i) => { const q = (a - x) ** 2 + (b - y) ** 2; if (q < d) { d = q; best = i; } });
    return best;
  };
  canvas.addEventListener("mousemove", e => { const i = near(e); i < 0 ? tip.hidden = true : tell(tip, `${points.name[i]}. Theme: ${names.get(points.theme[i])}`, e.clientX, e.clientY); });
  canvas.addEventListener("mouseleave", () => { tip.hidden = true; });
  draw();
  addEventListener("resize", draw);
}

async function catalogue() {
  const c = await ask("analytics/catalogue"), rated = c.ratings.reduce((a, b) => a + b, 0);
  return `<div class="figures"><div><b>${number(c.products)}</b><span>products</span></div><div><b>${number(c.brands)}</b><span>brands</span></div><div><b>${number(c.types)}</b><span>product types</span></div><div><b>${percent(c.on_offer)}</b><span>on offer</span></div></div>
    <div class="two"><section class="part"><h2>Products in each department</h2><p></p>${bars(c.departments.map(d => ({ ...d, value: d.products, link: link("/shop", { category: d.name }) })), { tip: r => `${r.name}: ${percent(r.products / c.products)} of the store` })}</section>
      <section class="part"><h2>Ratings</h2><p>${percent(c.rated)} of the products have one. Rounded to the nearest half star.</p>${columns(c.ratings.map((n, i) => ({ name: 1 + i / 2, value: n })), { tip: x => `${x.name} stars: ${number(x.value)} products, ${percent(x.value / rated)}` })}</section></div>
    <section class="part"><h2>Prices</h2><p></p><div class="scroll"><table><thead><tr><th>Department</th><th class="n">Products</th><th class="n">Middle price</th><th class="n">Average price drop</th><th class="n">Average rating</th></tr></thead>
      <tbody>${c.departments.map(d => `<tr><td>${esc(d.name)}</td><td class="n">${number(d.products)}</td><td class="n">${rupees(d.price)}</td><td class="n">${percent(d.off)}</td><td class="n">${d.rating ? d.rating.toFixed(1) : "none"}</td></tr>`).join("")}</tbody></table></div></section>`;
}

export async function page(url, store) {
  const at = url.pathname.replace(/^\/analytics\/?/, "/").replace(/^\/$/, "");
  const make = { "": nlp.overview, "/text": nlp.reading, "/models": nlp.models, "/results": nlp.results, "/search": inside, "/themes": themes,
    "/shopping": shopping, "/catalogue": catalogue }[at] || nlp.overview;
  let made = await make(url, store), after;
  if (Array.isArray(made)) [made, after] = made;
  return ["Analytics", `<h1>Analytics</h1><nav class="tabs" aria-label="Analytics">${TABS.map(([path, name]) => `<a href="/analytics${path}"${path === at ? ' aria-current="page"' : ""}>${name}</a>`).join("")}</nav>${made}`, after];
}

// ---------------------------------------------------------------- hover notes
function tell(tip, text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = Math.min(x + 14, innerWidth - width - 8) + "px";
  tip.style.top = (y + 18 + height > innerHeight ? y - height - 10 : y + 18) + "px";
}
document.addEventListener("mousemove", event => {
  const tip = $("#tip"), on = event.target.closest?.("[data-tip]");
  if (on) tell(tip, on.dataset.tip, event.clientX, event.clientY); else if (!event.target.closest?.(".map")) tip.hidden = true;
});
document.addEventListener("submit", event => {
  if (!event.target.matches("[data-ask]")) return;
  event.preventDefault();
  const q = new FormData(event.target).get("q").trim();
  if (q) { history.pushState(null, "", link(event.target.dataset.ask, { q })); dispatchEvent(new PopStateEvent("popstate")); }
});
