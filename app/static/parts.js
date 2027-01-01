// Small pieces every page uses.
export const esc = text => String(text ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
export const rupees = n => "₹" + Number(n).toLocaleString("en-IN", { maximumFractionDigits: n % 1 ? 2 : 0, minimumFractionDigits: n % 1 ? 2 : 0 });
export const number = n => Number(n).toLocaleString("en-US");
export const percent = n => (n > 0 && n < 0.01 ? "under 1%" : Math.round(n * 100) + "%");
export const several = (n, one, many = one + "s") => `${number(n)} ${n === 1 ? one : many}`;
export const link = (path, values = {}) => {
  const query = new URLSearchParams(Object.entries(values).filter(([, v]) => v !== "" && v != null)).toString();
  return path + (query ? "?" + query : "");
};
export const $ = (selector, inside = document) => inside.querySelector(selector);

export function when(seconds) {
  const date = new Date(seconds * 1000), days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 864e5);
  const time = date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  return days === 0 ? `today at ${time}` : days === 1 ? `yesterday at ${time}` : date.toLocaleDateString("en-GB", { day: "numeric", month: "long" }) + ` at ${time}`;
}

export async function ask(path, body) {
  const answer = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .catch(() => { throw new Error("The store isn't running. Start run_demo.bat again, then reload this page."); });
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong. Reload the page.");
  return data;
}

// ---------------------------------------------------------------- photos
// The dataset has no photos, so the browser gets them live from Bing by product name. Nothing is saved in the project.
const bing = words => "https://tse1.mm.bing.net/th?" + new URLSearchParams({ q: words, w: 400, h: 400, rs: 1, pid: "Api", mkt: "en-IN", adlt: "strict" });

export const photo = product => `<span class="photo"><img src="${esc(bing(product.photo[0]))}" alt="" loading="lazy" referrerpolicy="no-referrer"
  data-next="${esc(JSON.stringify(product.photo.slice(1)))}" data-name="${esc(product.name)}"></span>`;

const COLOURS = ["#c8483b", "#d98324", "#8a9a35", "#3f8f5c", "#2f8a86", "#3b75b3", "#6d569f", "#a94b85"];

function drawnPack(name) {      // no photo found, or no internet: a plain pack with the product's name
  const words = name.split(/ - |,|\(/)[0].split(/\s+/).slice(0, 5), lines = [];
  for (const word of words) {
    if (lines.length && (lines.at(-1) + " " + word).length <= 11) lines[lines.length - 1] += " " + word; else lines.push(word);
  }
  const colour = COLOURS[[...name].reduce((sum, c) => (sum * 31 + c.charCodeAt(0)) >>> 0, 7) % COLOURS.length];
  const text = lines.slice(0, 4).map((l, i) => `<text x="50" y="${66 + i * 13}" text-anchor="middle" font-size="12.5" font-weight="700" textLength="${Math.min(l.length * 6.1, 58)}" lengthAdjust="spacingAndGlyphs" fill="${colour}">${esc(l)}</text>`).join("");
  return `<svg viewBox="0 0 100 130" aria-hidden="true"><path d="M14 10h72l4 116q-40 6-80 0z" fill="${colour}"/><path d="M14 10h72l.5 12h-73z" fill="#000" opacity=".16"/><rect x="18" y="48" width="64" height="62" rx="4" fill="#fff" opacity=".94"/>${text}</svg>`;
}

function nextPhoto(img) {
  const left = JSON.parse(img.dataset.next || "[]");
  if (left.length && navigator.onLine) {
    img.dataset.next = JSON.stringify(left.slice(1));
    img.src = bing(left[0]);
  } else img.parentElement.innerHTML = drawnPack(img.dataset.name);
}
// Bing answers with a tiny grey camera when it finds nothing
document.addEventListener("load", e => { if (e.target.matches?.(".photo img")) e.target.naturalWidth < 120 ? nextPhoto(e.target) : e.target.classList.add("in"); }, true);
document.addEventListener("error", e => { if (e.target.matches?.(".photo img")) nextPhoto(e.target); }, true);

// ---------------------------------------------------------------- cart buttons
export const cart = new Map();                           // product id -> how many
export const buy = id => {
  const count = cart.get(id) || 0;
  return `<div class="buy" data-buy="${id}">${count
    ? `<div class="count"><button data-set="${count - 1}" aria-label="One less">−</button><span>${count}</span><button data-set="${count + 1}" aria-label="One more">+</button></div>`
    : `<button class="add" data-set="1">Add</button>`}</div>`;
};
export function useCart(items) {
  cart.clear();
  items.forEach(i => cart.set(i.id, i.count));
  $("#cart-count").textContent = items.reduce((sum, i) => sum + i.count, 0);
  document.querySelectorAll("[data-buy]").forEach(old => {
    const id = Number(old.dataset.buy), had = old.contains(document.activeElement) && document.activeElement.getAttribute("aria-label");
    old.outerHTML = buy(id);
    if (had !== false) { const now = $(`[data-buy="${id}"]`); (now.querySelector(`[aria-label="${had}"]`) || now.querySelector("button"))?.focus({ preventScroll: true }); }
  });
}

// ---------------------------------------------------------------- shelves
// one small bar per model, filled when the product is in that model's own top 100
export const votes = (names, all) => `<span class="votes" title="${esc(names.length ? "In the top 100 of " + names.join(", ") : "In no model's own top 100. It's the average that put it here")}"><span aria-hidden="true">${
  Array.from({ length: all }, (_, i) => `<i${i < names.length ? ' class="on"' : ""}></i>`).join("")}</span>${names.length} of ${all} models agree</span>`;

export const item = (p, why = "", plain = false) => `<article class="item">
  <a class="stand" href="/product/${p.id}" tabindex="-1" aria-hidden="true">${photo(p)}</a>
  <div class="edge"><span class="tag"><b>${rupees(p.price)}</b>${p.old_price && !plain ? `<s>${rupees(p.old_price)}</s>` : ""}</span></div>
  <div class="about"><h3><a href="/product/${p.id}" title="${esc(p.name)}">${esc(p.name)}</a></h3>
    <p class="by"><span>${esc(p.brand)}</span>${p.rating ? `<span>★ ${p.rating.toFixed(1)}</span>` : ""}</p>
    ${why ? `<div class="why">${why}</div>` : ""}${buy(p.id)}</div></article>`;

const arrow = d => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`;
export const shelf = ({ title, text = "", more = "", products, why = () => "", plain = false }) => products.length ? `<section class="block">
  <div class="head"><div><h2>${title}</h2>${text ? `<p>${text}</p>` : ""}</div>${more}
    <div class="push"><button data-push="-1" aria-label="Back">${arrow("M10 3 5 8l5 5")}</button><button data-push="1" aria-label="Forward">${arrow("m6 3 5 5-5 5")}</button></div></div>
  <div class="shelf">${products.map(p => item(p, why(p), plain)).join("")}</div></section>` : "";

export function setArrows(inside = document) {
  inside.querySelectorAll(".shelf").forEach(row => {
    const [back, on] = row.parentElement.querySelectorAll("[data-push]");
    const check = () => { back.disabled = row.scrollLeft < 4; on.disabled = row.scrollLeft + row.clientWidth > row.scrollWidth - 4; };
    row.addEventListener("scroll", check, { passive: true });
    check();
  });
}

let hide;
export function note(html) {
  const box = $("#note");
  box.innerHTML = html;
  box.classList.add("up");
  clearTimeout(hide);
  hide = setTimeout(() => box.classList.remove("up"), 4000);
}
export const joined = words => words.length < 3 ? words.map(esc).join(" and ") : words.length === 3
  ? `${esc(words[0])}, ${esc(words[1])} and ${esc(words[2])}` : `${esc(words[0])}, ${esc(words[1])} and ${words.length - 2} more`;
