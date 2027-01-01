// The NLP pages: the whole pipeline, one text read by every model, how the models work, and where they fail.
import { ask, esc, link, number, percent } from "./parts.js";
import { FULL, NETWORKS, SHORT, bars, columns, key, lines, shade, wireLines } from "./charts.js";

const three = v => v.toFixed(3);
const chance = v => v < 0.01 ? "<1%" : Math.round(v * 100) + "%";
const big = n => n >= 1e6 ? (n / 1e6).toFixed(1) + " million" : number(n);
const pick = (label, name, all, now) => `<label class="pick">${label}<select data-param="${name}">${all.map(([v, t]) => `<option value="${esc(v)}"${v === now ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
const noResults = `<div class="empty"><h2>No results on this computer yet</h2><p>Close the store and start run_demo.bat again. It downloads them from DagsHub.</p></div>`;

// ---------------------------------------------------------------- overview
export async function overview() {
  const r = await ask("analytics/results");
  if (!r.models.length || !r.system.length) return noResults;
  const [all, clusters] = r.system, best = [...r.models].sort((a, b) => b.precision_full_text - a.precision_full_text);
  const steps = [
    ["Read the text", `Clean ${number(r.products)} product descriptions and split them into words. The vocabulary has ${number(r.vocab)} words.`, "/analytics/text", "Try it with your own text"],
    ["Turn it into numbers", `The RNN, LSTM, GRU, Transformer and HMM learned ${r.types} product types from the text. SBERT came pre-trained. TF-IDF is the baseline.`, "/analytics/models", "How each model works"],
    ["Find the themes", `K-Means groups the SBERT vectors into ${r.themes} broad themes.`, "/analytics/themes", "See the themes"],
    ["Join them into clusters", `Themes that are alike become ${r.clusters} clusters. They decide where a search looks.`, "/analytics/themes?cluster=2", "See a cluster"],
    ["Recommend", `Every model scores the products in the closest clusters. ${Math.round(r.w * 100)}% of the final score comes from the models we trained.`, "/analytics/search", "Look inside a search"]];
  const rows = [{ name: "All together", value: all.precision_full_text, ours: true }, ...best.map(m => ({ name: m.model, value: m.precision_full_text }))];
  return `<section class="part"><h2>From a product's text to a recommendation</h2><p>This is what happens before the store can suggest anything.</p>
      <ol class="steps">${steps.map(([title, text, to, more]) => `<li><h3>${title}</h3><p>${text}</p><a class="plain" href="${to}">${more}</a></li>`).join("")}</ol></section>
    <div class="two part"><section class="part"><h2>How good is it?</h2><p>Precision@10 on the ${r.final ? "test" : "validation"} set: out of 10 recommended products, how many are the same type. Random picks score 0.01.</p>
        ${bars(rows, { show: x => three(x.value), most: 1, quiet: x => !x.ours, tip: x => `${x.name}: ${three(x.value)}` })}</section>
      <section class="part"><h2>What that means</h2><p></p><ul class="says">
        <li><b>Together beats alone.</b> All the models together score ${three(all.precision_full_text)}. The best single one, ${esc(best[0].model)}, scores ${three(best[0].precision_full_text)}.</li>
        <li><b>The clusters save work.</b> Looking only in the closest clusters means checking ${percent(clusters.share_searched)} of the products. The score only goes from ${three(all.precision_full_text)} to ${three(clusters.precision_full_text)}.</li>
        <li><b>Learning our products helps.</b> SBERT as it comes scores ${three(r.models.find(m => m.model === "SBERT as it comes")?.precision_full_text || 0)}. With a small layer trained on our product types it scores ${three(r.models.find(m => m.model === "SBERT + our layer")?.precision_full_text || 0)}.</li>
        </ul><a class="plain" href="/analytics/results">All the results</a></section></div>`;
}

// ---------------------------------------------------------------- one text, step by step
const EXAMPLES = ["Anti dandruff shampoo with lemon", "Crunchy chicken snack for dogs", "Organic green tea bags with mint", "Soft toothbrush for kids"];

export async function reading(url, store) {
  const text = (url.searchParams.get("q") || EXAMPLES[1]).slice(0, 200), dept = url.searchParams.get("dept") || "";
  const [t, w] = await Promise.all([ask("analytics/text", { text }), ask(link("analytics/words", { department: dept }))]);
  const top = Math.max(...t.words.map(x => x.tfidf), 0.01), shown = t.words.slice(0, t.shown), unknown = t.words.filter(x => x.id == null).length;
  const short = t.words.length > t.shown ? ` Only the first ${t.shown} words are shown.` : "";
  const guess = (name, list, more = "", main = false) => `<div class="guess${main ? " main" : ""}"><h3>${esc(name)}</h3>${bars(list.map(([n, v]) => ({ name: n, value: v })), { most: 1, show: x => esc(chance(x.value)) })}${more}</div>`;
  const back = m => t.words.length < 2 ? "" : `<p>Read backwards: ${m.backwards[0] === m.top[0][0] ? "same guess" : `<b>${esc(m.backwards[0])}</b>`}, ${esc(chance(m.backwards[1]))}</p>`;
  const wide = Math.max(...(t.attention || [[0]]).flat(), 0.01), points = v => { const n = Math.round(v * 100); return n > 0 ? "+" + n : n < 0 ? "−" + -n : "0"; };
  return [`<form class="ask" data-ask="/analytics/text"><input name="q" value="${esc(text)}" maxlength="200" aria-label="Text to read"><button class="big">Read it</button></form>
    <nav class="parts" aria-label="Examples">${EXAMPLES.map(e => `<a href="${esc(link("/analytics/text", { q: e }))}"${e === text ? ' aria-current="page"' : ""}>${e}</a>`).join("")}</nav>
    <section class="part"><h2>1. Clean it and split it into words</h2><p>Lowercase, no numbers, no punctuation. The number under a word is its place in our vocabulary, where 2 is the most common word. The neural networks only see these numbers.</p>
      <ol class="tokens">${t.words.map(x => `<li${x.id == null ? ' class="new"' : ""} data-tip="${esc(x.id == null ? "Not in our vocabulary. The models read it as an unknown word" : `Used by ${number(x.products)} train products. TF-IDF weight ${x.tfidf.toFixed(2)}${x.hmm ? "" : ". Too rare for the HMM, which reads it as an unknown word"}`)}"><b>${esc(x.word)}</b><span>${x.id ?? "unknown"}</span><i style="width:${Math.round(x.tfidf / top * 100)}%"></i></li>`).join("")}</ol>
      <p>The line under each word is its TF-IDF weight. Rare words count more, and words like "for" and "with" don't count.${unknown ? ` ${unknown === 1 ? "One word isn't" : `${unknown} words aren't`} in our vocabulary.` : ""}${t.pieces.length ? ` SBERT cuts words into its own pieces: <b>${t.pieces.map(esc).join(" ")}</b>` : ""}</p></section>
    <section class="part"><h2>2. Every model guesses what it is</h2><p>They learned ${store.typesLearned || "about 400"} product types from the train products. The full list of guesses is also the model's vector: texts with similar guesses end up close together. Reading the words backwards shows which models care about word order.</p>
      <div class="guesses">${guess("All together", t.together, "", true)}${t.models.map(m => guess(m.name, m.top, back(m))).join("")}</div></section>
    ${t.words.length > 1 ? `<section class="part"><h2>3. Which words mattered</h2><p>We remove one word at a time and check how much the belief in <b>${esc(t.best)}</b> drops, in percentage points. Dark purple means the guess needed that word. Brown means the word was pulling the model away.${short}</p>
      <div class="scroll"><table class="heat"><thead><tr><th>Model</th>${shown.map(x => `<th class="n">${esc(x.word)}</th>`).join("")}</tr></thead><tbody>${t.models.map(m => `<tr><td>${esc(m.name)}</td>${m.words.map(v => `<td class="n" style="${shade(v)}">${points(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>` : ""}
    ${t.attention ? `<section class="part"><h2>4. What our Transformer looks at</h2><p>Before it guesses, every word looks at all the words and decides which ones matter to it. Each row is one word, and the row adds up to 100%. It shows where the model looks, not why it decides.${short}</p>
      <div class="scroll"><table class="heat look"><thead><tr><th>This word looks at</th>${shown.map(x => `<th class="n">${esc(x.word)}</th>`).join("")}</tr></thead><tbody>${t.attention.map((row, i) => `<tr><td>${esc(shown[i].word)}</td>${row.map(v => `<td class="n" style="${shade(v / wide)}">${Math.round(v * 100)}%</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>` : ""}
    <section class="part"><h2>The text behind the models</h2><p>Only from the products we trained on.</p>
      <div class="figures"><div><b>${big(w.words)}</b><span>words in total</span></div><div><b>${number(w.vocab)}</b><span>words in the vocabulary</span></div><div><b>${w.median}</b><span>words in a typical product</span></div><div><b>${percent(w.covered)}</b><span>of the text is the 3,000 most common words</span></div></div>
      <div class="two"><div><div class="title"><div><h3>${dept ? `Words that stand out in ${esc(dept)}` : "Most common words"}</h3><p>Share of products that use the word.</p></div>${pick("Department", "dept", [["", "The whole store"], ...store.departments.map(d => [d.name, d.name])], dept)}</div>
        ${bars(w.common.map(x => ({ name: x.word, value: x.share })), { show: x => percent(x.value) })}</div>
        <div><h3>Choices we made because of this</h3><ul class="says"><li><b>We keep ${w.kept} words of each text.</b> ${percent(w.cut)} of the products are longer than that, and we cut the rest.</li><li><b>The HMM only knows 3,000 words.</b> They already cover ${percent(w.covered)} of the text. Every other word becomes "unknown".</li><li><b>One in three training batches shows only the product name.</b> People type short searches, so the models have to practise on short text.</li></ul></div></div></section>`, wireLines];
}

// ---------------------------------------------------------------- the models
const ABOUT = {
  rnn: "Reads one word at a time and keeps a single memory. Every new word overwrites a bit of it, so the start of a long text fades. It's the weakest of the five.",
  lstm: "An RNN with a second, long-term memory. Small gates decide what to keep, what to forget and what to use now. It handles long descriptions much better.",
  gru: "A lighter LSTM with two gates and one memory. It scores close to the LSTM and needed fewer epochs.",
  transformer: "Doesn't read in order. Every word looks at all the other words at once and decides which ones matter. Ours has 2 layers and 4 attention heads, trained from scratch.",
  hmm: "A separate small model for each product type. It moves through hidden states, and each state likes certain words. The type whose model explains the text best wins. It's statistics, not a neural network.",
  sbertnet: "SBERT stays frozen. On top we trained two small layers that turn its 384 numbers into our product types.",
  sbert: "A Transformer that already learned English from huge amounts of text. It never saw our labels. It makes the themes, and it helps with product types the others never saw.",
  tfidf: "The baseline. It counts words and gives rare ones more weight. It knows nothing about meaning or word order." };

export async function models(url) {
  const m = await ask(link("analytics/models", { kind: url.searchParams.get("type") || "" }));
  const facts = x => [x.size ? `${big(x.size)} numbers ${x.key === "sbert" ? "inside" : "learned"}` : "", x.key === "sbert" ? "no training by us" : x.seconds ? `${x.seconds >= 1 ? Math.round(x.seconds) : "under 1"} s of training` : "", x.epoch ? `best at epoch ${x.epoch}` : ""].filter(Boolean).join(", ");
  const series = field => Object.entries(m.history).map(([k, h]) => ({ name: NETWORKS[k][0], colour: NETWORKS[k][1], points: h.epoch.map((e, i) => [e, h[field][i]]) }));
  const names = Object.keys(m.history).map(k => NETWORKS[k]), t = m.tuning, at = t ? t.w.indexOf(m.w) : -1;
  return [`<section class="part"><h2>Eight ways to read the same text</h2><p>The topic asks for an RNN, LSTM, GRU, HMM and Transformer. All five are here, and every search uses all eight. The percentage is how often the model's first guess was the right product type on the validation set.</p>
      <div class="models">${m.models.map(x => `<article><header><h3>${esc(x.name)}</h3>${x.accuracy ? `<b>${percent(x.accuracy)}</b>` : ""}</header><p>${ABOUT[x.key] || ""}</p><small>${facts(x)}</small></article>`).join("")}</div></section>
    ${names.length ? `<section class="part"><h2>How the neural networks learned</h2><p>One epoch means the model has seen every train product once. We stop when 5 epochs in a row bring nothing new, and keep the best one.</p>${key(names)}
      <div class="two"><div><h3>First guess right, validation set</h3>${lines({ series: series("val_accuracy"), x: "Epoch", show: percent, low: 0, high: 0.8 })}</div><div><h3>Loss on the train set, lower is better</h3>${lines({ series: series("train_loss"), x: "Epoch", show: v => v.toFixed(1), low: 0, high: 6, steps: 3 })}</div></div></section>` : ""}
    ${m.hmm.length ? `<section class="part"><div class="title"><div><h2>Inside one HMM</h2><p>Nobody told it what the hidden states mean. It found them by itself. Some states like product words, others like the small words between them.</p></div>${pick("Product type", "type", m.types.map(k => [k, k]), m.type)}</div>
      <div class="scroll"><table><thead><tr><th>State</th><th class="n">Texts start here</th><th>Favourite words</th><th>Most likely next</th></tr></thead><tbody>${m.hmm.map((s, i) => `<tr><td>${i + 1}</td><td class="n">${s.start < 0.005 ? "almost never" : percent(s.start)}</td><td><b>${s.words.slice(0, 3).map(esc).join(", ")}</b>, ${s.words.slice(3).map(esc).join(", ")}</td><td>${s.next === i + 1 ? "stays here" : `state ${s.next}`}, ${percent(s.chance)}</td></tr>`).join("")}</tbody></table></div></section>` : ""}
    <div class="two part">${m.states ? `<section class="part"><h2>How many hidden states?</h2><p>With 1 state, word order means nothing. More states help a little, so order matters a little. We use ${m.states.states[m.states.val_accuracy.indexOf(Math.max(...m.states.val_accuracy))]}.</p>
        ${bars(m.states.states.map((s, i) => ({ name: `${s} ${s === 1 ? "state" : "states"}`, value: m.states.val_accuracy[i] })), { most: 1, show: x => (x.value * 100).toFixed(1) + "%" })}</section>` : ""}
      ${t ? `<section class="part"><h2>How much should our models count?</h2><p>0 means only SBERT and TF-IDF decide, 1 means only the models we trained. After ${m.w} the line is almost flat, so we stop there. SBERT and TF-IDF help with new product types.</p>
        ${lines({ series: [{ name: "Precision@10", colour: FULL, points: t.w.map((v, i) => [v, t.precision_at_10[i]]) }], x: "Weight", show: v => v.toFixed(2), low: 0.5, high: 0.9, dot: at >= 0 ? [m.w, t.precision_at_10[at], `we use ${m.w}`] : null })}</section>` : ""}</div>`, wireLines];
}

// ---------------------------------------------------------------- results
export async function results(url) {
  const [r, g] = await Promise.all([ask("analytics/results"), ask("analytics/mistakes")]);
  if (!r.models.length) return noResults;
  const order = [...r.models].sort((a, b) => b.precision_full_text - a.precision_full_text), set = r.final ? "test" : "validation";
  const bar = (v, colour, what) => `<span><i style="width:${v * 82}%;background:${colour}" data-tip="${what}: ${three(v)}"></i>${three(v)}</span>`;
  const rows = (list, name) => `<div class="pairs">${list.map(m => `<em>${esc(m[name])}</em><div>${bar(m.precision_full_text, FULL, "Full description")}${bar(m.precision_name_only, SHORT, "Only the name")}</div>`).join("")}</div>`;
  const system = r.system.map(s => ({ ...s, label: s.version.replace("All models, search ", "").replace(/^./, c => c.toUpperCase()) + ` (${percent(s.share_searched)})` }));
  const chosen = g && (g.models.find(m => m.key === url.searchParams.get("model")) || g.models.at(-1));
  const types = list => bars(list.map(([name, value, n]) => ({ name, value, n })), { long: true, most: 1, show: x => percent(x.value), tip: x => `${x.name}: ${Math.round(x.value * x.n)} of ${x.n} right` });
  return `<section class="part"><h2>Are the recommendations right?</h2><p>Precision@10: out of 10 recommended products, how many have the same type as the product we searched with. 1 would be perfect, random picks score 0.01. Measured on the ${set} set.</p>${key([["Searching with the full description", FULL], ["Searching with only the name", SHORT]])}
      <div class="two"><div><h3>Each model alone</h3>${rows(order, "model")}</div><div><h3>All models together, by where we look</h3>${rows(system, "label")}</div></div></section>
    ${g ? `<section class="part"><h2>Can the models tell what a product is?</h2><p>How often the first guess is the right type, on ${number(g.products)} test products the models never saw. There are ${r.types} types to choose from. "In 5" means the right type was among the first five guesses.</p>
      <div class="scroll"><table class="heat many"><thead><tr><th>Model</th><th class="n">First guess</th><th class="n">In 5</th>${g.departments.map(d => `<th class="n" data-tip="${number(d.products)} test products">${esc(d.name)}</th>`).join("")}</tr></thead>
      <tbody>${[...g.models].sort((a, b) => b.right - a.right).map(m => `<tr><td>${esc(m.name)}</td>${[m.right, m.five, ...m.departments].map((v, i) => `<td class="n${i < 2 ? " total" : ""}" style="${shade(v)}">${percent(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>
    <section class="part"><div class="title"><div><h2>Where they get confused</h2><p>The most common wrong guesses. Many of them are hard for people too.</p></div>${pick("Model", "model", [...g.models].reverse().map(m => [m.key, m.name]), chosen.key)}</div>
      <div class="scroll"><table><thead><tr><th>Real type</th><th>Guessed instead</th><th class="n">Times</th><th>For example</th></tr></thead><tbody>${chosen.mixed.map(x => `<tr><td>${esc(x.real)}</td><td>${esc(x.guess)}</td><td class="n">${x.count}</td><td class="quiet">${esc(x.example)}</td></tr>`).join("")}</tbody></table></div></section>
    <div class="two part"><section class="part"><h2>Easiest types</h2><p>All models together, types with 10 or more test products.</p>${types(g.easy)}</section><section class="part"><h2>Hardest types</h2><p>Mostly types that overlap with another one.</p>${types(g.hard)}</section></div>` : ""}
    <section class="part"><h2>The numbers in a table</h2><p></p><div class="scroll"><table><thead><tr><th>Model</th><th>Learned from</th><th class="n">Full description</th><th class="n">Only the name</th><th class="n">Training time</th></tr></thead>
      <tbody>${order.map(m => `<tr><td>${esc(m.model)}</td><td>${esc(m.learned_from)}</td><td class="n">${three(m.precision_full_text)}</td><td class="n">${three(m.precision_name_only)}</td><td class="n">${m.training_seconds >= 1 ? Math.round(m.training_seconds) + " s" : m.training_seconds ? "under 1 s" : "none"}</td></tr>`).join("")}</tbody></table></div></section>`;
}
