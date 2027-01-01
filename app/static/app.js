// The store's pages. Every page is a function that returns HTML.
import { $, ask, buy, cart, esc, item, joined, link, note, number, percent, photo, rupees, setArrows, several, shelf, useCart, votes, when } from "./parts.js";
import * as analytics from "./analytics.js";

const main = $("#main"), box = $("#find"), ideas = $("#ideas");
let store = null, turn = 0;

// ---------------------------------------------------------------- pages
const STARTERS = ["green tea", "dog food", "anti dandruff shampoo", "pasta sauce", "toothbrush for kids", "water bottle"];

const reads = (title, rows) => rows.length ? `<div class="reads"><h2>${title}</h2><ul>${rows.map(r => `<li><b>${r.name}</b>${r.note ? `<span>${r.note}</span>` : ""}
  ${rows.length > 1 ? `<i style="width:${Math.max(r.weight * 100, 2).toFixed(1)}%" title="${esc(percent(r.weight))} of the weight"></i>` : ""}</li>`).join("")}</ul></div>` : "";

async function home() {
  const h = await ask("home"), known = h.searches.length || h.orders.length;
  const agree = p => votes(p.agree, h.models);
  const top = known ? `<section class="you"><div><h1>Picked for you</h1>
      <p>${h.models} models read your ${[h.search_count && several(h.search_count, "search", "searches"), h.order_count && several(h.order_count, "order")].filter(Boolean).join(" and ")},
        then looked for the closest of ${number(store.products)} products.</p>
      <p>The bars under a product are the models. A filled one has that product in its own top 100.</p>
      <p><a class="plain" href="/analytics">How it works</a> <a class="plain" href="/analytics/shopping">Change what it knows</a></p></div>
    ${reads("You searched for", h.liked.map(g => ({ name: joined(g.texts), weight: g.weight, note: g.read ? `The models read this as ${esc(g.read[0])}, ${percent(g.read[1])} sure` : "" })))}
    ${reads("You bought", h.bought.map(k => ({ name: esc(k.type), weight: k.weight })))}</section>`
    : `<div class="hello"><h1>Search for something. This page will remember.</h1>
    <p>Our models turn your searches and orders into recommendations. They don't know you yet, so start with one of these:</p>
    <div class="parts">${STARTERS.map(t => `<a href="${esc(link("/search", { q: t }))}">${esc(t)}</a>`).join("")}</div></div>`;
  const searches = h.searches.map(s => shelf({
    title: `Because you searched for ${joined(s.texts)}`,
    text: `${s.texts.length > 1 ? "These searches mean about the same thing. " : ""}The closest themes are ${s.themes.slice(0, 2).map(t => `<b>${esc(t)}</b>`).join(" and ")}${s.themes.length > 2 ? ` and ${s.themes.length - 2} more` : ""}, so we compared ${number(s.checked)} products.
      <a class="plain" href="${esc(link("/analytics/search", { q: s.texts[0] }))}">How each model scored them</a>`,
    more: `<a class="plain" href="${esc(link("/search", { q: s.texts[0] }))}">See all</a>`,
    products: s.products, plain: true, why: p => (s.texts.length > 1 ? `<span>For ${esc(p.because)}</span>` : "") + agree(p) }));
  const orders = shelf({ title: "Because of what you bought", text: `Products with descriptions like the ones in your ${h.order_count === 1 ? "order" : `${h.order_count} orders`}.`,
    more: `<a class="plain" href="/orders">Your orders</a>`, products: h.orders, plain: true, why: p => `<span>Like ${esc(p.because)}</span>` + agree(p) });
  const nearby = shelf({ title: "Something a little different", text: "From other themes in the same clusters as the things you like.",
    more: `<a class="plain" href="/analytics/themes">See the clusters</a>`, products: h.nearby, plain: true, why: p => `<span>From ${esc(p.because)}</span>` });
  const starter = shelf({ title: "One from every theme", text: "Our models sorted the store into themes. This is the most typical product of each one.", products: h.starter, plain: true, why: p => `<span>${esc(p.because)}</span>` });
  const clusters = new Map();
  store.themes.forEach(t => clusters.set(t.cluster, [...(clusters.get(t.cluster) || []), t]));
  const themes = `<section class="block"><div class="head"><div><h2>Themes our models found</h2><p>${store.themes.length} themes in ${clusters.size} clusters, made only by reading the descriptions.${known ? " The marked ones match what you searched for or bought." : ""}</p></div></div>
    <div class="themes">${[...clusters.values()].map(list => `<section><h3>${esc(list[0].cluster_name)}</h3>${list.map(t => `<a href="/theme/${t.id}"${h.themes.includes(t.id) ? ' class="yours"' : ""}>${esc(t.name)}</a>`).join("")}</section>`).join("")}</div></section>`;
  // the strongest search first, then the orders, then the other searches
  return ["Baqala", top + [searches[0], orders, ...searches.slice(1), nearby, starter].join("") + themes];
}

const WHERE = { cluster: "Closest clusters", theme: "Closest theme only", all: "Every product" };
const SORTS = { best: "Best match", low: "Price, low to high", high: "Price, high to low", rating: "Rating", off: "Biggest price drop" };
const options = (all, now) => Object.entries(all).map(([k, v]) => `<option value="${k}"${k === now ? " selected" : ""}>${v}</option>`).join("");

async function search(url, fresh) {
  const text = (url.searchParams.get("q") || "").trim(), where = url.searchParams.get("where") || "cluster", sort = url.searchParams.get("sort") || "best";
  if (!text) return home();
  box.value = text;
  const found = await ask("search", { text, where, save: fresh });
  const by = { low: p => p.price, high: p => -p.price, rating: p => -(p.rating || 0), off: p => p.old_price ? p.price / p.old_price : 1 }[sort];
  const products = by ? [...found.products].sort((a, b) => by(a) - by(b)) : found.products;
  if (found.known) store.searches = [text.toLowerCase(), ...store.searches.filter(s => s !== text.toLowerCase())];
  return [text, `<div class="title"><div><h1>${esc(text)}</h1><p>The ${found.products.length} closest products</p></div>
      <label class="pick">Where to look<select data-param="where">${options(WHERE, where)}</select></label>
      <label class="pick">Sort by<select data-param="sort">${options(SORTS, sort)}</select></label></div>
    ${found.known ? "" : `<p class="warn">None of these words are in our products, so this is only a guess. It isn't saved for your home page.</p>`}
    <div class="how"><span>Nearest themes <b>${found.themes.map(esc).join(" and ")}</b></span>
      <span>Looked at <b>${number(found.checked)}</b> of ${number(found.all)} products</span>
      <a class="plain" href="${esc(link("/analytics/search", { q: text }))}">See how each model scored them</a></div>
    <div class="rows">${products.map(p => item(p)).join("")}</div>`];
}

async function shop(url) {
  const theme = url.pathname.startsWith("/theme/") ? Number(url.pathname.split("/")[2]) : -1;
  const at = Object.fromEntries(url.searchParams), page = Number(at.page) || 1, sort = at.sort || "best";
  const found = await ask(link("browse", { category: at.category, part: at.part, theme, sort, page }));
  const here = theme >= 0 ? store.themes.find(t => t.id === theme) : store.departments.find(d => d.name === at.category);
  if (!here) return missing();
  const parts = here.parts ? `<nav class="parts" aria-label="Parts of ${esc(here.name)}">${["", ...here.parts].map(p =>
    `<a href="${esc(link("/shop", { category: at.category, part: p }))}"${(at.part || "") === p ? ' aria-current="page"' : ""}>${esc(p) || "All"}</a>`).join("")}</nav>` : "";
  const turnTo = n => esc(link(url.pathname, { ...at, page: n }));
  return [here.name, `<div class="title"><div><h1>${esc(at.part || here.name)}</h1>
      <p>${several(found.count, "product")}${theme >= 0 ? `. Part of the cluster ${esc(here.cluster_name)}` : ""}</p></div>
      <label class="pick">Sort by<select data-param="sort">${options({ ...SORTS, best: "Most typical" }, sort)}</select></label></div>${parts}
    <div class="rows">${found.products.map(p => item(p)).join("")}</div>
    ${found.pages > 1 ? `<nav class="pages" aria-label="Pages">${page > 1 ? `<a class="plain" href="${turnTo(page - 1)}">Previous</a>` : ""}<span>Page ${page} of ${found.pages}</span>${page < found.pages ? `<a class="plain" href="${turnTo(page + 1)}">Next</a>` : ""}</nav>` : ""}`];
}

async function product(url) {
  const p = await ask("product/" + encodeURIComponent(url.pathname.split("/")[2]));
  return [p.name, `<nav class="crumbs" aria-label="Where you are"><a href="${esc(link("/shop", { category: p.category }))}">${esc(p.category)}</a><a href="${esc(link("/shop", { category: p.category, part: p.sub_category }))}">${esc(p.sub_category)}</a></nav>
    <div class="one"><div><div class="stand">${photo(p)}</div><div class="edge"></div></div>
      <div><h1>${esc(p.name)}</h1><p class="by"><span>${esc(p.brand)}</span>${p.rating ? `<span>★ ${p.rating.toFixed(1)}</span>` : ""}</p>
        <p class="price"><b>${rupees(p.price)}</b>${p.old_price ? `<s>${rupees(p.old_price)}</s><em>${percent(1 - p.price / p.old_price)} off</em>` : ""}</p>${buy(p.id)}
        <p class="story">${esc(p.description)}</p>
        <dl class="facts"><dt>Type</dt><dd>${esc(p.type)}</dd><dt>Theme</dt><dd><a class="plain" href="/theme/${p.theme}">${esc(p.theme_name)}</a></dd><dt>Cluster</dt><dd>${esc(p.cluster_name)}</dd></dl></div></div>
    ${shelf({ title: "Similar products", products: p.similar })}`];
}

const line = (p, middle, sum) => `<div class="line"><a href="/product/${p.id}" tabindex="-1" aria-hidden="true">${photo(p)}</a>
  <div><a href="/product/${p.id}">${esc(p.name)}</a><p class="by"><span>${esc(p.brand)}</span></p></div>${middle}<span class="sum">${rupees(sum)}</span></div>`;

async function showCart() {
  const c = await ask("cart");
  useCart(c.items);
  if (!c.items.length) return ["Cart", `<div class="empty"><h1>Your cart is empty</h1><p>Add something, and similar products will show up here.</p><a class="big" href="/">Go to the home page</a></div>`];
  return ["Cart", `<h1>Cart</h1><div class="till"><div>${c.items.map(p => line(p, buy(p.id), p.price * p.count)).join("")}</div>
      <aside class="bill"><h2>Your order</h2><div><span>${several(c.count, "item")}</span><span>${rupees(c.total + c.saved)}</span></div>
        ${c.saved > 0 ? `<div><span>Price drops</span><span>−${rupees(c.saved)}</span></div>` : ""}<div class="all"><span>Total</span><span>${rupees(c.total)}</span></div>
        <button class="big" data-do="order">Complete order</button><p>This is a demo, so nothing is paid or delivered.</p></aside></div>
    ${shelf({ title: "Similar to your cart", products: c.similar, why: p => c.items.length > 1 ? `Like ${esc(p.because)}` : "" })}`];
}

async function orders(url) {
  const all = await ask("orders"), done = Number(url.searchParams.get("done"));
  if (!all.length) return ["Orders", `<div class="empty"><h1>No orders yet</h1><p>Fill the cart and press Complete order. The home page then gets a shelf based on what you bought.</p><a class="big" href="/">Go to the home page</a></div>`];
  const top = all.some(o => o.number === done) ? `<div class="done"><div><h1>Order ${done} is complete</h1><p>Your home page now recommends products similar to these.</p></div><a class="big" href="/">See your home page</a></div>` : "<h1>Orders</h1>";
  return ["Orders", top + all.map(o => `<section class="order"><header><b>Order ${o.number}</b><span>${when(o.time)}</span><span>${rupees(o.total)}</span>
      <button class="plain" data-do="again" data-items="${esc(JSON.stringify(o.items.map(i => [i.id, i.count])))}">Put all of it in the cart</button></header>
    ${o.items.map(i => line(i, `<span class="mid quiet">${i.count} × ${rupees(i.paid)}</span>`, i.count * i.paid)).join("")}</section>`).join("")];
}

const missing = () => ["Not found", `<div class="empty"><h1>There's no page here</h1><p>The address may be old. Try a search instead.</p><a class="big" href="/">Go to the home page</a></div>`];

// ---------------------------------------------------------------- moving between pages
async function show({ fresh = false, keep = false } = {}) {
  const mine = ++turn, url = new URL(location.href), path = url.pathname;
  let page;
  try {
    page = await (path === "/" ? home() : path === "/search" ? search(url, fresh) : path === "/shop" || path.startsWith("/theme/") ? shop(url)
      : path.startsWith("/product/") ? product(url) : path === "/cart" ? showCart() : path === "/orders" ? orders(url)
      : path.startsWith("/analytics") ? analytics.page(url, store) : missing());
  } catch (error) {
    page = ["Problem", `<div class="empty"><h1>That didn't work</h1><p>${esc(error.message)}</p><a class="big" href="/">Go to the home page</a></div>`];
  }
  if (mine !== turn) return;                             // the shopper already went somewhere else
  document.title = page[0] === "Baqala" ? "Baqala" : `${page[0]} | Baqala`;
  main.innerHTML = page[1];
  page[2]?.();
  setArrows(main);
  const tab = main.querySelector(".tabs [aria-current]");
  if (tab) tab.parentElement.scrollLeft = tab.offsetLeft - (tab.parentElement.clientWidth - tab.offsetWidth) / 2;   // on a phone the tabs scroll sideways
  if (path !== "/search") box.value = "";
  document.querySelectorAll("#aisles a").forEach(a => a.toggleAttribute("aria-current", path === "/shop" && new URL(a.href).searchParams.get("category") === url.searchParams.get("category")));
  if (!keep) scrollTo(0, 0);
}
function go(address, keep = false) {
  const same = address === location.pathname + location.search;
  history[same ? "replaceState" : "pushState"](null, "", address);
  closeIdeas();
  $("#note").classList.remove("up");
  return show({ fresh: !same, keep });
}
addEventListener("popstate", () => show());

document.addEventListener("click", async event => {
  const a = event.target.closest("a[href^='/']");
  if (a && !event.ctrlKey && !event.metaKey && !event.shiftKey && event.button === 0) {
    event.preventDefault();
    await go(a.getAttribute("href"));
    return main.focus({ preventScroll: true });
  }
  const push = event.target.closest("[data-push]");
  if (push) {
    const row = push.closest(".block").querySelector(".shelf");
    return row.scrollBy({ left: Number(push.dataset.push) * row.clientWidth * 0.85, behavior: "smooth" });
  }
  const set = event.target.closest("[data-set]"), act = event.target.closest("[data-do]");
  try {
    if (set) {
      const id = Number(set.closest("[data-buy]").dataset.buy), had = cart.get(id) || 0, now = await ask("cart", { id, count: Math.min(Number(set.dataset.set), 99) });
      useCart(now.items);
      if (location.pathname === "/cart") await show({ keep: true });
      else if (!had) note(`Added to your cart <a href="/cart">View cart</a>`);
    } else if (act?.dataset.do === "order") {
      act.disabled = true;
      const order = await ask("orders", {});
      useCart([]);
      await go(link("/orders", { done: order.number }));
    } else if (act?.dataset.do === "again") {
      let now;
      for (const [id, count] of JSON.parse(act.dataset.items)) now = await ask("cart", { id, count: Math.min((cart.get(id) || 0) + count, 99) });
      useCart(now.items);
      note(`Added to your cart <a href="/cart">View cart</a>`);
    } else if (act?.dataset.do === "forget") {
      await ask("history/forget", { text: act.dataset.text });
      store.searches = store.searches.filter(s => s !== act.dataset.text);
      await show({ keep: true });
    } else if (act?.dataset.do === "sure") {
      act.outerHTML = `<button class="plain" data-do="clear">Yes, clear all searches and orders</button>`;
    } else if (act?.dataset.do === "clear") {
      await ask("history/clear", {});
      store.searches = [];
      await show();
      note("Your searches and orders are cleared");
    }
  } catch (error) { if (act) act.disabled = false; note(esc(error.message)); }
});
document.addEventListener("change", event => {
  const name = event.target.dataset?.param;
  if (!name) return;
  const url = new URL(location.href);
  url.searchParams.set(name, event.target.value);
  url.searchParams.delete("page");
  history.pushState(null, "", url);
  show({ keep: true });
});

// ---------------------------------------------------------------- the search box
let chosen = -1;
function closeIdeas() { ideas.hidden = true; chosen = -1; box.setAttribute("aria-expanded", "false"); box.removeAttribute("aria-activedescendant"); }
function openIdeas() {
  if (!store) return;
  const typed = box.value.trim().toLowerCase();
  const past = store.searches.filter(s => s !== typed && s.includes(typed)).slice(0, typed ? 4 : 7);
  const types = typed.length > 1 ? store.types.filter(t => t.toLowerCase().includes(typed) && !past.includes(t.toLowerCase())).slice(0, 6) : [];
  ideas.innerHTML = [...past.map(s => [s, "searched before"]), ...types.map(t => [t.toLowerCase(), ""])]
    .map(([s, why], i) => `<li id="idea${i}" role="option" aria-selected="false" data-idea="${esc(s)}">${esc(s)}<small>${why}</small></li>`).join("");
  chosen = -1;
  ideas.hidden = !ideas.children.length;
  box.setAttribute("aria-expanded", String(!ideas.hidden));
}
box.addEventListener("input", openIdeas);
box.addEventListener("focus", openIdeas);
box.addEventListener("blur", () => setTimeout(closeIdeas, 150));
box.addEventListener("keydown", event => {
  if (event.key === "Escape") return closeIdeas();
  if (ideas.hidden || !["ArrowDown", "ArrowUp"].includes(event.key)) return;
  event.preventDefault();
  const last = ideas.children.length - 1;
  chosen = event.key === "ArrowDown" ? (chosen >= last ? 0 : chosen + 1) : (chosen <= 0 ? last : chosen - 1);
  [...ideas.children].forEach((li, i) => li.setAttribute("aria-selected", String(i === chosen)));
  box.setAttribute("aria-activedescendant", "idea" + chosen);
  box.value = ideas.children[chosen].dataset.idea;
});
ideas.addEventListener("mousedown", event => { const li = event.target.closest("li"); if (li) { event.preventDefault(); box.blur(); go(link("/search", { q: li.dataset.idea })); } });
$(".find").addEventListener("submit", event => { event.preventDefault(); const q = box.value.trim(); if (q) { box.blur(); go(link("/search", { q })); } });

// ---------------------------------------------------------------- opening the store
async function open() {
  for (;;) {
    let s;
    try { s = await ask("start"); } catch (error) { s = { error: error.message }; }
    if (s.ready) { store = s; break; }
    main.innerHTML = s.error ? `<div class="opening"><h1>The store can't open</h1><p>${esc(s.error)}</p></div>`
      : `<div class="opening"><h1>Opening the store</h1><p class="quiet">${esc(s.step)}</p><div class="run"><i></i></div></div>`;
    await new Promise(r => setTimeout(r, s.error ? 4000 : 700));
  }
  $("#aisles").innerHTML = store.departments.map(d => `<a href="${esc(link("/shop", { category: d.name }))}">${esc(d.name)}</a>`).join("");
  useCart((await ask("cart")).items);
  // a reload is not a new search, but a link typed or opened by hand is
  await show({ fresh: performance.getEntriesByType("navigation")[0]?.type === "navigate" });
}
open();
