/* bioasq-verify UI: results explorer (static, reads data.json) and live check (needs `make app`).
 * All text from data or the API goes through esc() before it reaches innerHTML. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f3 = (x) => (x == null ? "–" : Number(x).toFixed(3));
const sgn = (x, d = 3) => (x == null ? "–" : (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d));
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const TYPE_LABEL = { all: "All types", yesno: "Yes/no", factoid: "Factoid", list: "List", summary: "Summary" };

const ICON = {
  home: '<path d="M4 11l8-7 8 7v9H4z"/><path d="M10 20v-6h4v6"/>',
  results: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  judges: '<path d="M12 3v18M5 7h14M5 7l-3 7a3.5 3.5 0 0 0 6 0zM19 7l-3 7a3.5 3.5 0 0 0 6 0z"/>',
  m3: '<path d="M4 18c4-10 12-10 16 0"/><path d="M12 8V4"/>',
  check: '<path d="M9 11l2 2 4-4"/><path d="M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0z"/>',
  paper: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/>',
  ok: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
};
const icon = (k, size = 17) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[k]}</svg>`;

const ROUTES = [
  ["#/", "Overview", "home"],
  ["#/results", "Results explorer", "results"],
  ["#/judges", "Judges", "judges"],
  ["#/abstain", "Abstention (M3)", "m3"],
  ["#/check", "Live check", "check"],
];
const PAPER = "https://github.com/TauhidSakib/bioasq-verify/raw/master/paper/bioasq-verify-draft.pdf";

let DATA = null;
let API = null; // health object when the local server is running
const state = { ds: "test", type: "all", metric: "rouge_su4", sel: null };

/* ---------- tooltip ---------- */
const tip = $("#tip");
document.addEventListener("pointermove", (e) => {
  const t = e.target.closest?.("[data-tip]");
  if (!t) { tip.hidden = true; return; }
  tip.innerHTML = t.getAttribute("data-tip");
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
});

/* ---------- charts (plain SVG) ---------- */
// Forest plot: one row per item, a CI line and a point; hollow + muted when the CI includes 0.
const chartW = () => Math.max(520, Math.min(1000, ($("#main").clientWidth || 1000) - 80));
function forest(rows, { fmt = (v) => sgn(v), zero = 0, width = chartW(), label = "" } = {}) {
  const rowH = 34, top = 12, left = 248, right = 92, bottom = 34;
  const h = top + rows.length * rowH + bottom;
  const xs = rows.flatMap((r) => [r.lo ?? r.mean, r.hi ?? r.mean]).concat([zero]);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  const pad = (hi - lo || 1) * 0.08; lo -= pad; hi += pad;
  const X = (v) => left + ((v - lo) / (hi - lo)) * (width - left - right);
  const ticks = niceTicks(lo, hi, 5);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1, dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const tfmt = (t) => sgn(t, dec);
  let s = `<svg viewBox="0 0 ${width} ${h}" style="max-width:${width}px" role="img" aria-label="${esc(label)}">`;
  s += `<g class="axis">`;
  for (const t of ticks) s += `<line class="grid" x1="${X(t)}" x2="${X(t)}" y1="${top - 4}" y2="${h - bottom + 4}"/><text x="${X(t)}" y="${h - 12}" text-anchor="middle">${esc(tfmt(t))}</text>`;
  s += `</g><line class="zero" x1="${X(zero)}" x2="${X(zero)}" y1="${top - 6}" y2="${h - bottom + 6}"/>`;
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const ns = r.sig === false;
    s += `<g class="${ns ? "ns" : ""}">`;
    s += `<rect class="hit" x="0" y="${y - rowH / 2}" width="${width}" height="${rowH}" data-tip="${esc(r.tip || "")}"/>`;
    s += `<text class="lab ink" x="0" y="${y - 2}" style="pointer-events:none">${esc(r.label)}</text>`;
    if (r.sub) s += `<text class="lab" x="0" y="${y + 12}" style="pointer-events:none;font-size:11.5px">${esc(r.sub)}</text>`;
    if (r.lo != null) s += `<line class="ci" x1="${X(r.lo)}" x2="${X(r.hi)}" y1="${y}" y2="${y}" style="pointer-events:none"/>`;
    s += `<circle class="pt" cx="${X(r.mean)}" cy="${y}" r="5" style="pointer-events:none"/>`;
    s += `<text class="val" x="${width - 2}" y="${y + 4}" text-anchor="end" style="pointer-events:none">${esc(fmt(r.mean))}${ns ? " n.s." : ""}</text>`;
    s += `</g>`;
  });
  return s + `</svg>`;
}

// Horizontal bars from 0 (for rates); value labels at the end.
function bars(rows, { fmt = f3, max = 1, width = chartW(), label = "" } = {}) {
  const rowH = 30, top = 6, left = 248, right = 70, bottom = 8;
  const h = top + rows.length * rowH + bottom;
  const X = (v) => left + (v / max) * (width - left - right);
  let s = `<svg viewBox="0 0 ${width} ${h}" style="max-width:${width}px" role="img" aria-label="${esc(label)}">`;
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    s += `<rect class="hit" x="0" y="${y}" width="${width}" height="${rowH}" data-tip="${esc(r.tip || "")}"/>`;
    s += `<text class="lab ink" x="0" y="${y + rowH / 2 + 4}" style="pointer-events:none">${esc(r.label)}</text>`;
    const w = Math.max(X(r.value) - left, 2);
    s += `<path class="bar ${r.dim ? "dim" : ""}" d="M${left} ${y + 8}h${w - 4}a4 4 0 0 1 4 4v${rowH - 24}a4 4 0 0 1 -4 4h${-(w - 4)}z" style="pointer-events:none"/>`;
    if (r.lo != null) s += `<line class="zero" x1="${X(r.lo)}" x2="${X(r.hi)}" y1="${y + rowH / 2}" y2="${y + rowH / 2}" style="stroke:var(--ink);pointer-events:none"/>`;
    s += `<text class="val" x="${width - 2}" y="${y + rowH / 2 + 4}" text-anchor="end" style="pointer-events:none">${esc(fmt(r.value))}</text>`;
  });
  return s + `</svg>`;
}

function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(Math.abs(t) < 1e-12 ? 0 : +t.toFixed(10));
  return out;
}

/* ---------- shared bits ---------- */
const head = (title, sub, crumbs) => `<header class="head"><div class="grow">${crumbs ? `<div class="crumbs">${crumbs}</div>` : ""}<h1>${esc(title)}</h1><p>${sub}</p></div></header>`;
const status = (cls, text, ic) => `<span class="status ${cls}">${ic ? icon(ic, 12) : ""}${esc(text)}</span>`;
const ciTxt = (c, d = 3) => (c && c.lo != null ? `<span class="ci-txt">[${sgn(c.lo, d)}, ${sgn(c.hi, d)}]</span>` : "");
const sys = (ds, run) => DATA.datasets[ds].systems[run];
const cell = (ds, run, t = "all") => sys(ds, run)?.by_type?.[t];

function nav() {
  const h = location.hash || "#/";
  $("#nav").innerHTML = ROUTES.map(([href, label, ic]) => `<a href="${href}" ${h.split("?")[0] === href ? 'aria-current="page"' : ""}>${icon(ic)}<span class="lbl">${esc(label)}</span>${href === "#/check" ? `<span class="count" id="nav-api">${API ? "local" : ""}</span>` : ""}</a>`).join("")
    + `<a href="${PAPER}" target="_blank" rel="noopener noreferrer">${icon("paper")}<span class="lbl">Paper draft (PDF)</span></a>`;
}

/* ---------- Overview ---------- */
function overview() {
  const L = (r) => cell("test", r);
  const b1 = L("test_b1_llama3_v3"), m1 = L("test_m1_llama3"), m2 = L("test_m2_llama3"), m2k = L("test_m2k_llama3");
  const ens = L("test_b2_ensemble_v3"), em2k = L("test_m2k_ensemble");
  const jt = cell("jtrain", "jtrain_m2k_llama3"), pq = cell("pubmedqa", "pqa_m2k_llama3");
  const hs = DATA.holm_summary, J = DATA.judges;

  const ledger = (label, c) => {
    const full = c.fully_sup.mean, fb = c.fallback_rate.mean, part = Math.max(0, 1 - full - fb);
    const seg = (v, k, t) => (v > 0 ? `<span class="${k}" style="flex-grow:${v}" data-tip="${esc(t)}: <span class='mono'>${pct(v)}</span>"></span>` : "");
    return `<div class="ledger-row"><div class="name">${esc(label)}</div><div class="ledger-bar">${seg(full, "k-ok", "Every claim supported")}${seg(part, "k-warn", "At least one unsupported claim")}${seg(fb, "k-run", "Fallback sentence (no answer)")}</div></div>`;
  };

  const findings = [
    [m1.paired.rouge_su4.sig ? status("warn", "ROUGE drops") : status("ok", "Holds"), "M1 drop",
      `Support ${f3(b1.support_rate.mean)} → ${f3(m1.support_rate.mean)}, but ROUGE-SU4 changes by <span class="num">${sgn(m1.paired.rouge_su4.mean, 4)}</span> ${ciTxt(m1.paired.rouge_su4, 4)} and ${pct(m1.fallback_rate.mean)} of answers become the fallback sentence.`],
    [status(m2.paired.r155_su4_f.sig ? "warn" : "ok", m2.paired.r155_su4_f.sig ? "Mixed" : "Holds"), "M2 rewrite",
      `Support ${f3(m2.support_rate.mean)}; ROUGE-SU4 <span class="num">${sgn(m2.paired.rouge_su4.mean, 4)}</span> ${ciTxt(m2.paired.rouge_su4, 4)} ${m2.paired.rouge_su4.sig ? "(significant)" : "(not significant)"}; with ROUGE-1.5.5 <span class="num">${sgn(m2.paired.r155_su4_f.mean, 4)}</span> ${m2.paired.r155_su4_f.sig ? "(significant)" : "(not significant)"}.`],
    [status(m2k.paired.rouge_su4.sig && m2k.paired.rouge_su4.mean < 0 ? "warn" : "ok", m2k.paired.rouge_su4.sig ? "ROUGE drops" : "Holds"), "M2k rewrite, keep if empty",
      `Unsupported claims per answer <span class="num">${sgn(m2k.paired.n_unsup.mean)}</span> ${ciTxt(m2k.paired.n_unsup)}, ROUGE-SU4 <span class="num">${sgn(m2k.paired.rouge_su4.mean, 4)}</span> ${ciTxt(m2k.paired.rouge_su4, 4)}, no fallback answers. Chosen after the test run, so it was then checked on new data (next two rows).`],
    [status(jt.paired.n_unsup.sig && !jt.paired.rouge_su4.sig ? "ok" : "err", jt.paired.n_unsup.sig && !jt.paired.rouge_su4.sig ? "Holds" : "Fails"), "Pre-registered: older BioASQ",
      `${jt.n} unseen questions: unsupported per answer <span class="num">${sgn(jt.paired.n_unsup.mean)}</span>, ROUGE-SU4 <span class="num">${sgn(jt.paired.rouge_su4.mean, 4)}</span> ${ciTxt(jt.paired.rouge_su4, 4)}.`],
    [status(pq.paired.rouge_su4.sig ? "err" : "ok", pq.paired.rouge_su4.sig ? "Prediction fails" : "Holds"), "Pre-registered: PubMedQA",
      `${pq.n} questions: unsupported per answer <span class="num">${sgn(pq.paired.n_unsup.mean)}</span>, but ROUGE-SU4 <span class="num">${sgn(pq.paired.rouge_su4.mean, 4)}</span> ${ciTxt(pq.paired.rouge_su4, 4)}, so the "no ROUGE drop" prediction fails here. Reported as it came out.`],
    [status("ok", "Holds"), "Ensemble + M2k",
      `Support ${f3(ens.support_rate.mean)} → ${f3(em2k.support_rate.mean)}; ROUGE-SU4 <span class="num">${sgn(em2k.paired.rouge_su4.mean, 4)}</span> ${ciTxt(em2k.paired.rouge_su4, 4)} ${em2k.paired.rouge_su4.sig ? "(significant)" : "(not significant)"}.`],
    [status("", `${hs.rejected} of ${hs.tests}`), "Holm correction",
      `${hs.rejected} of the ${hs.tests} primary paired tests stay significant after Holm-Bonferroni correction.`],
  ];
  // the ensemble row's label is data driven too
  if (em2k.paired.rouge_su4.sig) findings[5][0] = status("warn", "ROUGE drops");

  $("#main").innerHTML = head("Claim checking for BioASQ ideal answers",
    `Does checking each sentence of an LLM answer against the evidence raise support without lowering ROUGE? Llama 3.1 8B and a three-model ensemble on ${b1.n} BioASQ test questions, judged by Claude. <a href="#/results">Explore every result</a> or <a href="#/check">check your own answer</a>.`)
    + `<section class="block"><div class="section"><h2>Answers on the test set</h2><span class="tag">Llama 3.1 8B, n = ${b1.n}</span></div>
      <div class="ledgers">${ledger("B1 baseline", b1)}${ledger("M1 drop", m1)}${ledger("M2 rewrite", m2)}${ledger("M2k rewrite, keep if empty", m2k)}</div>
      <div class="ledger-keys"><span><i class="k-ok"></i>Every claim supported <b>${pct(b1.fully_sup.mean)} → ${pct(m2k.fully_sup.mean)}</b></span><span><i class="k-warn"></i>At least one unsupported claim</span><span><i class="k-run"></i>Fallback sentence <b>M1 ${pct(m1.fallback_rate.mean)}</b></span></div>
      <dl class="metrics">
        <div><dt>Claim support, B1 → M2k</dt><dd>${f3(m2k.support_rate.mean)}<small>from ${f3(b1.support_rate.mean)}</small></dd></div>
        <div><dt>Δ unsupported / answer</dt><dd>${sgn(m2k.paired.n_unsup.mean)}<small>${m2k.paired.n_unsup.sig ? "sig." : "n.s."}</small></dd></div>
        <div><dt>Δ ROUGE-SU4</dt><dd>${sgn(m2k.paired.rouge_su4.mean, 4)}<small>${m2k.paired.rouge_su4.sig ? "sig." : "n.s."}</small></dd></div>
        <div><dt>Holm-corrected tests</dt><dd>${hs.rejected}<small>of ${hs.tests} significant</small></dd></div>
        <div><dt>Filter judge κ vs humans</dt><dd>${f3(J.claim_sonnet.all.kappa)}<small>Sonnet</small></dd></div>
      </dl></section>
    <section class="block"><div class="section"><h2>Findings</h2><span class="tag">95% paired bootstrap CIs, 2000 resamples</span></div><ul class="findings">${findings.map(([s, t, d]) => `<li><div>${s}</div><div><div class="t">${esc(t)}</div><div class="d">${d}</div></div></li>`).join("")}</ul></section>
    <section class="block"><div class="section"><h2>Cost</h2></div><p class="lede">${DATA.costs.judged_claims_unique.toLocaleString()} unique claims judged; logged list price of all Claude calls $${DATA.costs.total_usd_list_price.toFixed(2)} (run through the local Claude Code CLI). ${DATA.costs.refused_claims} claim was refused by the model and counted as not supported.</p></section>`;
}

/* ---------- Results explorer ---------- */
const METRIC = {
  rouge_su4: ["Δ ROUGE-SU4", (v) => sgn(v, 4), "our ROUGE-SU4 F, max over reference answers"],
  r155_su4_f: ["Δ ROUGE-SU4 (1.5.5)", (v) => sgn(v, 4), "ROUGE-1.5.5-style SU4 F (rouge-metric)"],
  n_unsup: ["Δ unsupported / answer", (v) => sgn(v, 3), "unsupported claims per answer, EVAL judge (Haiku)"],
  fully_sup: ["Δ fully supported", (v) => sgn(v, 3), "share of answers with every claim supported"],
  words: ["Δ words", (v) => sgn(v, 1), "answer length in words"],
};

function results() {
  const D = DATA.datasets[state.ds];
  const runs = Object.keys(D.systems).filter((r) => D.systems[r].by_type[state.type]);
  const order = (r) => { const s = D.systems[r]; return (s.baseline ? 1 : 0) * 10 + (s.generator === "Ensemble" ? 5 : 0) + ["B1", "B2", "B3", "M1", "M1K", "M2", "M2K"].indexOf(s.code) * 0.1; };
  runs.sort((a, b) => order(a) - order(b) || a.localeCompare(b, undefined, { numeric: true }));
  const [mLabel, mFmt, mDesc] = METRIC[state.metric];
  const paired = runs.filter((r) => D.systems[r].baseline && D.systems[r].by_type[state.type].paired);
  const lbl = (r) => `${D.systems[r].method}`;
  const sub = (r) => { const b = D.systems[D.systems[r].baseline]; return `${D.systems[r].generator} vs ${b ? (b.generator === D.systems[r].generator ? b.method : `${b.generator} ${b.method.split(" ")[0]}`) : "baseline"}`; };
  const rows = paired.map((r) => {
    const c = D.systems[r].by_type[state.type], p = c.paired[state.metric];
    return { label: lbl(r), sub: sub(r), mean: p.mean, lo: p.lo, hi: p.hi, sig: p.sig,
      tip: `<b>${esc(lbl(r))}</b> · ${esc(D.systems[r].generator)}<br>${esc(mLabel)} <span class="mono">${esc(mFmt(p.mean))} [${esc(mFmt(p.lo))}, ${esc(mFmt(p.hi))}]</span><br>${p.sig ? "CI excludes 0" : "not significant (CI includes 0)"} · n = ${p.n}` };
  });
  const tabs = Object.entries(DATA.datasets).map(([k, v]) => `<button role="tab" aria-selected="${k === state.ds}" data-ds="${k}">${esc(v.label)}<span class="n">${Object.values(v.systems)[0].by_type.all.n}</span></button>`).join("");
  const types = ["all", ...DATA.types].filter((t) => Object.values(D.systems).some((s) => s.by_type[t]));
  const radio = (name, opts, cur) => `<div class="radio" role="radiogroup" aria-label="${esc(name)}">${opts.map(([v, l]) => `<button role="radio" aria-checked="${v === cur}" data-${name}="${v}">${esc(l)}</button>`).join("")}</div>`;

  const table = `<div class="table-wrap"><table><thead><tr><th>System</th><th class="num">Support</th><th class="num">Unsup. / answer</th><th class="num">Fully supported</th><th class="num">Fallback</th><th class="num">ROUGE-SU4</th><th class="num">Δ ROUGE-SU4</th><th class="num">Δ unsup.</th><th class="num">Words</th></tr></thead><tbody>${runs.map((r, i) => {
    const s = D.systems[r], c = s.by_type[state.type], p = c.paired;
    return `<tr style="--i:${i}" class="${s.baseline ? "click" : "base"} ${state.sel === r ? "sel" : ""}" data-run="${esc(r)}"><td><div class="name">${esc(s.method)}</div><div class="sub-line">${esc(s.generator)} · <span class="tag">${esc(r)}</span></div></td>
      <td class="num"><b>${f3(c.support_rate.mean)}</b><div>${ciTxt(c.support_rate).replace(/[+]/g, "")}</div></td>
      <td class="num">${f3(c.unsup_per_q.mean)}</td><td class="num">${pct(c.fully_sup.mean)}</td><td class="num">${pct(c.fallback_rate.mean)}</td>
      <td class="num">${c.rouge_su4.mean.toFixed(4)}</td>
      <td class="num">${p ? `<b>${sgn(p.rouge_su4.mean, 4)}</b>${p.rouge_su4.sig ? "" : " <span class='tag'>n.s.</span>"}<div>${ciTxt(p.rouge_su4, 4)}</div>` : '<span class="tag">baseline</span>'}</td>
      <td class="num">${p ? `<b>${sgn(p.n_unsup.mean)}</b>${p.n_unsup.sig ? "" : " <span class='tag'>n.s.</span>"}<div>${ciTxt(p.n_unsup)}</div>` : ""}</td>
      <td class="num">${c.words.mean.toFixed(1)}</td></tr>`;
  }).join("")}</tbody></table></div>`;

  let detail = "";
  if (state.sel && D.systems[state.sel]?.baseline) {
    const s = D.systems[state.sel];
    const trows = DATA.types.filter((t) => s.by_type[t]?.paired).map((t) => {
      const p = s.by_type[t].paired[state.metric];
      return { label: TYPE_LABEL[t], sub: `n = ${p.n}`, mean: p.mean, lo: p.lo, hi: p.hi, sig: p.sig,
        tip: `<b>${esc(TYPE_LABEL[t])}</b><br>${esc(mLabel)} <span class="mono">${esc(mFmt(p.mean))} [${esc(mFmt(p.lo))}, ${esc(mFmt(p.hi))}]</span>` };
    });
    detail = `<section class="block"><div class="section"><h2>${esc(s.method)} by question type</h2><span class="tag">${esc(s.generator)} vs ${esc(D.systems[s.baseline].method)} · ${esc(mLabel)}</span><span class="spacer"></span><button class="btn sm quiet" data-close>Close</button></div><div class="chart">${forest(trows, { fmt: mFmt, label: `${mLabel} by type` })}</div></section>`;
  }

  $("#main").innerHTML = head("Results explorer",
    `Pick a dataset, a question type and a measure; the chart and table update. Every value was computed from the per-question rows in <span class="mono">results/</span> with the paper's bootstrap (2000 resamples, seed 13), so "All types" matches the paper.`)
    + `<div class="tabs" role="tablist" aria-label="Dataset">${tabs}</div>
    <div class="controls"><label class="field">Question type ${radio("type", types.map((t) => [t, TYPE_LABEL[t]]), state.type)}</label>
      <label class="field">Measure ${radio("metric", Object.entries(METRIC).map(([k, v]) => [k, v[0].replace("Δ ", "")]), state.metric)}</label></div>
    <section class="block"><div class="section"><h2>${esc(mLabel)} against each system's baseline</h2><span class="tag">${esc(TYPE_LABEL[state.type])} · ${esc(mDesc)}</span></div>
      <div class="legend"><span><i class="dot" style="background:var(--accent)"></i>CI excludes 0</span><span><i class="open"></i>not significant</span><span><i></i>95% paired bootstrap CI</span></div>
      <div class="chart">${rows.length ? forest(rows, { fmt: mFmt, label: mLabel }) : '<p class="empty">No paired systems here.</p>'}</div></section>
    ${detail}
    <section class="block"><div class="section"><h2>All systems</h2><span class="tag">click a row for its breakdown by question type</span></div>${table}</section>`;

  const again = () => { $("#main").classList.add("still"); results(); };
  $("#main").querySelectorAll("[data-ds]").forEach((b) => b.onclick = () => { state.ds = b.dataset.ds; state.sel = null; if (!DATA.datasets[state.ds].systems[Object.keys(DATA.datasets[state.ds].systems)[0]].by_type[state.type]) state.type = "all"; again(); });
  $("#main").querySelectorAll("[data-type]").forEach((b) => b.onclick = () => { state.type = b.dataset.type; again(); });
  $("#main").querySelectorAll("[data-metric]").forEach((b) => b.onclick = () => { state.metric = b.dataset.metric; again(); });
  $("#main").querySelectorAll("tr.click").forEach((tr) => tr.onclick = () => { state.sel = state.sel === tr.dataset.run ? null : tr.dataset.run; again(); });
  const cl = $("[data-close]"); if (cl) cl.onclick = () => { state.sel = null; again(); };
}

/* ---------- Judges ---------- */
const JUDGE_NAME = {
  claim_haiku: ["Claude Haiku 5.5, per claim", "EVAL judge (measures support)"],
  claim_sonnet: ["Claude Sonnet 5.5, per claim", "FILTER judge (used inside M1/M2)"],
  claim_opus: ["Claude Opus 5.5, per claim", ""],
  batch_haiku: ["Claude Haiku 5.5, batched", ""],
  batch_sonnet: ["Claude Sonnet 5.5, batched", ""],
  batch_opus: ["Claude Opus 5.5, batched", ""],
  minicheck_t5: ["MiniCheck-Flan-T5 (local)", "did not work"],
  "cascade_mc_t5>claim_haiku": ["Cascade: MiniCheck, then Haiku", "did not work"],
  open_deberta_distilled: ["Distilled open judge (DeBERTa)", "did not work"],
};
function judges() {
  const J = DATA.judges;
  const keys = Object.keys(JUDGE_NAME).filter((k) => J[k]);
  keys.sort((a, b) => J[b].all.kappa - J[a].all.kappa);
  const rows = keys.map((k) => {
    const j = J[k], ci = j.all.kappa_ci;
    return { label: JUDGE_NAME[k][0], value: Math.max(j.all.kappa, 0), lo: ci?.[0], hi: ci?.[1], dim: !k.startsWith("claim_") && !k.startsWith("batch_"),
      tip: `<b>${esc(JUDGE_NAME[k][0])}</b><br>κ all <span class="mono">${f3(j.all.kappa)}${ci ? ` [${f3(ci[0])}, ${f3(ci[1])}]` : ""}</span><br>κ labeller A <span class="mono">${f3(j.A.kappa)}</span> · B <span class="mono">${f3(j.B.kappa)}</span>` };
  });
  const table = `<div class="table-wrap"><table><thead><tr><th>Judge</th><th class="num">κ all</th><th class="num">κ A</th><th class="num">κ B</th><th class="num">Accuracy</th><th class="num">Unsup. F1</th><th class="num">$ / claim</th></tr></thead><tbody>${keys.map((k, i) => {
    const j = J[k];
    return `<tr style="--i:${i}"><td><div class="name">${esc(JUDGE_NAME[k][0])}</div>${JUDGE_NAME[k][1] ? `<div class="sub-line">${esc(JUDGE_NAME[k][1])}</div>` : ""}</td><td class="num"><b>${f3(j.all.kappa)}</b></td><td class="num">${f3(j.A.kappa)}</td><td class="num">${f3(j.B.kappa)}</td><td class="num">${f3(j.all.accuracy)}</td><td class="num">${f3(j.all.unsup_f1)}</td><td class="num">${j.cost?.usd_per_claim != null ? "$" + j.cost.usd_per_claim.toFixed(4) : "–"}</td></tr>`;
  }).join("")}</tbody></table></div>`;
  $("#main").innerHTML = head("Support judges against human labels",
    `Cohen's κ against ${J.claim_haiku.all.n} dev claims labelled by two people (A and B, about half each). Per-claim Claude judges were chosen; the local judges did not reach usable agreement and are reported as negative results.`)
    + `<section class="block"><div class="section"><h2>Agreement with humans (κ, all labels)</h2><span class="tag">bar = κ, line = 95% bootstrap CI where computed; pale bars are local judges</span></div><div class="chart">${bars(rows, { label: "kappa by judge" })}</div></section>
    <section class="block"><div class="section"><h2>Details</h2></div>${table}</section>`;
}

/* ---------- Abstention (M3) ---------- */
function abstain() {
  const M = DATA.m3;
  const blocks = Object.entries(M.by_type).map(([t, v]) => {
    const rows = v.curve.map((c) => ({ label: `agree ≥ ${c.min_agreement} of ${M.n_samples}`, value: c.selective_accuracy, lo: c.selective_accuracy_ci?.lo, hi: c.selective_accuracy_ci?.hi,
      tip: `<b>${esc(TYPE_LABEL[t])}</b>, answer only if ≥ ${c.min_agreement} of ${M.n_samples} samples agree<br>coverage <span class="mono">${pct(c.coverage)}</span> (${c.n_kept} of ${v.n})<br>accuracy <span class="mono">${f3(c.selective_accuracy)}</span>` }));
    return `<section class="block"><div class="section"><h2>${esc(TYPE_LABEL[t])}</h2><span class="tag">n = ${v.n} · greedy accuracy ${f3(v.greedy_accuracy.mean)} · vote ${f3(v.vote_accuracy_all.mean)}</span></div>
      <div class="chart">${bars(rows, { label: `${t} selective accuracy` })}</div>
      <div class="table-wrap"><table><thead><tr><th>Rule</th><th class="num">Coverage</th><th class="num">Answered</th><th class="num">Selective accuracy</th></tr></thead><tbody>${v.curve.map((c, i) => `<tr style="--i:${i}"><td>Answer if ≥ ${c.min_agreement} of ${M.n_samples} samples agree</td><td class="num">${pct(c.coverage)}</td><td class="num">${c.n_kept}</td><td class="num"><b>${f3(c.selective_accuracy)}</b> ${ciTxt(c.selective_accuracy_ci).replace(/[+]/g, "")}</td></tr>`).join("")}</tbody></table></div></section>`;
  });
  $("#main").innerHTML = head("Abstention (M3)", `${M.n_samples} samples at temperature 0.7 per test question; the system answers only when enough samples agree. Bars are selective accuracy with 95% CIs.`) + blocks.join("");
}

/* ---------- Live check ---------- */
const EXAMPLE = {
  type: "yesno",
  question: "Is metformin recommended as first-line drug therapy for type 2 diabetes?",
  snippets: [
    "Metformin is generally recommended as the initial pharmacological agent for most adults with type 2 diabetes, alongside lifestyle changes.",
    "Metformin lowers hepatic glucose production and rarely causes hypoglycaemia when used alone.",
    "Gastrointestinal side effects such as diarrhoea are the most common reason patients stop taking metformin.",
  ].join("\n\n"),
  answer: "Yes. Metformin is generally recommended as the first drug for most adults with type 2 diabetes. It often causes hypoglycaemia when used alone. Lactic acidosis is the most common reason patients stop taking it.",
};
let running = false;

function check() {
  const off = !API;
  $("#main").innerHTML = head("Live check", `Paste a biomedical question and its evidence snippets. A local model writes an answer, Claude checks each sentence against the snippets, and you see the M1 (drop) and M2k (rewrite, keep if empty) versions side by side.`)
    + (off ? `<div class="notice"><div class="grow"><b>The live check runs on your own machine.</b> This page is static, so there is no server to answer. Clone the repository and run:<pre class="cmd">make setup && make app      # then open http://127.0.0.1:8790/#/check</pre><div class="sub-line">Needs Ollama with llama3.1:8b (or qwen2.5:7b, mistral:7b) and a signed-in Claude Code CLI for the judge.</div></div></div>` : "")
    + `<div class="check-grid">
      <form class="form" id="f" autocomplete="off">
        <label class="field">Question<textarea id="q" rows="2" maxlength="600" required placeholder="e.g. Is X associated with Y?"></textarea></label>
        <div class="two">
          <label class="field">Question type<select id="t">${DATA.types.map((t) => `<option value="${t}">${TYPE_LABEL[t]}</option>`).join("")}</select></label>
          <label class="field">Generator<select id="g">${(API?.generators || ["llama3.1:8b"]).map((g) => `<option ${g === (API?.default_generator || "llama3.1:8b") ? "selected" : ""}>${esc(g)}</option>`).join("")}</select></label>
        </div>
        <label class="field">Evidence snippets, one per paragraph (blank line between)<textarea id="s" rows="11" maxlength="20000" required placeholder="Paste abstracts or snippets…"></textarea></label>
        <label class="field">Answer to check (optional; leave empty and the generator writes one)<textarea id="a" rows="3" maxlength="4000" placeholder="Paste an LLM answer to check it instead of generating one…"></textarea></label>
        <label class="field">Judge<select id="j">${(API?.judges || [["filter", "Claude Sonnet 5.5 (FILTER judge, as in M1/M2)"]]).map(([k, l]) => `<option value="${esc(k)}">${esc(l)}</option>`).join("")}</select></label>
        <div class="row"><button class="btn primary" id="go" ${off ? "disabled" : ""}>${icon("check", 15)}Check</button><button type="button" class="btn quiet" id="ex">Load example</button><button type="button" class="btn quiet" id="clr">Clear</button><span class="spacer"></span><span class="xs muted" id="cnt"></span></div>
        <p class="xs muted">The example (with two planted errors in its answer) was written for this demo; it is not BioASQ data. Inputs stay on your machine except the claim and snippets sent to Claude for judging.</p>
      </form>
      <div id="out"><div class="empty"><h3>No check yet</h3><p>Results appear here step by step.</p></div></div>
    </div>`;
  const q = $("#q"), s = $("#s"), t = $("#t");
  const count = () => { const n = s.value.split(/\n\s*\n/).filter((x) => x.trim()).length; $("#cnt").textContent = n ? `${n} snippet${n > 1 ? "s" : ""}` : ""; };
  s.oninput = count;
  $("#ex").onclick = () => { q.value = EXAMPLE.question; s.value = EXAMPLE.snippets; t.value = EXAMPLE.type; $("#a").value = EXAMPLE.answer; count(); };
  $("#clr").onclick = () => { q.value = s.value = $("#a").value = ""; count(); };
  $("#f").onsubmit = (e) => { e.preventDefault(); if (!off && !running) runCheck({ question: q.value.trim(), type: t.value, generator: $("#g").value, judge: $("#j").value, answer: $("#a").value.trim(), snippets: s.value.split(/\n\s*\n/).map((x) => x.trim()).filter(Boolean) }); };
}

const STEPS = [["generate", "Generate"], ["claims", "Split"], ["judge", "Judge"], ["rewrite", "Rewrite"], ["done", "Done"]];
function stepsHtml(now) {
  const i = STEPS.findIndex(([k]) => k === now);
  return `<ol class="steps" aria-label="Progress">${STEPS.map(([k, l], j) => `<li class="${j < i || now === "done" ? "done" : j === i ? "now" : ""}"><i></i><span>${l}</span></li>`).join("")}</ol>`;
}
const verdictTag = (v) => v == null ? '<span class="status">Checking…</span>' : v === "supported" ? status("ok", "Supported", "ok") : v === "refused" ? status("warn", "Refused (counts as not supported)") : status("err", "Not supported", "x");

async function runCheck(body) {
  running = true; $("#go").disabled = true;
  const st = { step: "generate", answer: null, claims: [], verdicts: {}, rewrites: {}, done: null, error: null, meta: null };
  const render = () => {
    const out = $("#out");
    let h = `<div class="notice ${st.error ? "err" : st.step === "done" ? "ok" : ""} is-live"><div class="grow">${stepsHtml(st.error ? null : st.step)}${st.error ? `<b>Stopped:</b> ${esc(st.error)}` : st.step === "done" ? "Check complete." : "Working… the judge takes a few seconds per sentence."}</div></div>`;
    if (st.answer != null) h += `<section class="sec"><h2>Generated answer</h2><div class="answer ${st.answer ? "" : "empty-a"}">${esc(st.answer || "(empty answer)")}</div>${st.meta ? `<div class="runmeta"><span>model <b>${esc(st.meta.model)}</b></span><span>generation <b>${st.meta.latency_s}s</b></span>${st.meta.exact != null ? `<span>exact answer <b>${esc(Array.isArray(st.meta.exact) ? st.meta.exact.join("; ") : st.meta.exact)}</b></span>` : ""}</div>` : ""}</section>`;
    if (st.claims.length) {
      const nOk = Object.values(st.verdicts).filter((v) => v.verdict === "supported").length, nDone = Object.keys(st.verdicts).length;
      h += `<section class="sec"><div class="section"><h2>Claims</h2><span class="tag">${nDone === st.claims.length ? `${nOk} of ${st.claims.length} supported` : `${nDone} of ${st.claims.length} judged`}</span></div><ul class="claims">${st.claims.map((c, i) => {
        const v = st.verdicts[i], rw = st.rewrites[i];
        return `<li><span class="n">${i + 1}</span><div><div class="c">${esc(c)}</div>${v?.quote ? `<div class="q">“${esc(v.quote)}”</div>` : ""}${rw ? `<div class="rw">Rewrite: ${rw.sentence ? `${esc(rw.sentence)} ${rw.verdict ? verdictTag(rw.verdict) : '<span class="status">Checking…</span>'}` : '<span class="muted">no usable rewrite</span>'}</div>` : ""}</div><div>${verdictTag(v?.verdict)}</div></li>`;
      }).join("")}</ul></section>`;
    } else if (st.answer != null && st.step !== "generate") h += `<section class="sec"><p class="muted small">No checkable sentences (a bare "yes"/"no" or sentences under three words are not claims).</p></section>`;
    if (st.done) {
      const d = st.done;
      h += `<section class="sec"><div class="section"><h2>Fixed answers</h2><span class="tag">same rules as the paper's M1 and M2k</span></div><div class="fixes">
        <div class="fix"><h3>M1 drop</h3><div class="answer">${esc(d.m1.answer)}</div><div class="sub-line">${d.m1.fallback ? "No claim was supported, so the answer became the fallback sentence." : `${d.m1.kept} of ${d.n_claims} sentences kept.`}</div></div>
        <div class="fix"><h3>M2k rewrite, keep if empty</h3><div class="answer">${d.m2k.parts.map((p) => p.rewritten ? `<ins title="rewritten from the evidence">${esc(p.text)}</ins>` : esc(p.text)).join(" ") || esc(d.m2k.answer)}</div><div class="sub-line">${d.m2k.flag_unverified ? "Nothing survived checking, so the original answer is kept and flagged as unverified." : `${d.m2k.kept_original} kept, ${d.m2k.rewrite_kept} of ${d.m2k.rewritten} rewrites accepted.`} Rewritten sentences are highlighted.</div></div>
      </div><div class="runmeta"><span>total time <b>${d.seconds}s</b></span><span>judge <b>${esc(d.judge_model)}</b></span><span>Claude list price <b>$${(d.cost_usd || 0).toFixed(4)}</b></span></div></section>`;
    }
    out.innerHTML = h;
  };
  render();
  try {
    const r = await fetch("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || `server answered ${r.status}`); }
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, k).trim(); buf = buf.slice(k + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.event === "step") st.step = ev.step;
        else if (ev.event === "answer") { st.answer = ev.answer; st.meta = ev; }
        else if (ev.event === "claims") st.claims = ev.claims;
        else if (ev.event === "verdict") st.verdicts[ev.i] = ev;
        else if (ev.event === "rewrite") st.rewrites[ev.i] = { ...(st.rewrites[ev.i] || {}), ...ev };
        else if (ev.event === "done") { st.done = ev; st.step = "done"; }
        else if (ev.event === "error") st.error = ev.message;
        render();
      }
    }
  } catch (e) { st.error = e.message; render(); }
  running = false; $("#go") && ($("#go").disabled = false);
}

/* ---------- boot ---------- */
const VIEWS = { "#/": overview, "#/results": results, "#/judges": judges, "#/abstain": abstain, "#/check": check };
function route() { $("#main").classList.remove("still"); nav(); (VIEWS[(location.hash || "#/").split("?")[0]] || overview)(); window.scrollTo(0, 0); }

async function boot() {
  try {
    DATA = await (await fetch("data.json", { cache: "no-cache" })).json();
  } catch {
    $("#main").innerHTML = `<div class="notice err">Could not load data.json. Build it with <code>python scripts/build_site.py</code>.</div>`;
    return;
  }
  const ctl = new AbortController(); setTimeout(() => ctl.abort(), 1500);
  try {
    const r = await fetch("/api/health", { signal: ctl.signal, cache: "no-store" });
    if (r.ok) API = await r.json();
  } catch { /* static hosting */ }
  $("#api-state").textContent = API ? `running · ${API.ollama === "ok" ? "Ollama ok" : "Ollama not reachable"} · ${API.claude === "ok" ? "Claude CLI ok" : "Claude CLI missing"}` : "not running (static page)";
  if (API && (API.ollama !== "ok" || API.claude !== "ok")) $("#api-state").classList.add("down");
  addEventListener("hashchange", route);
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (!location.hash.startsWith("#/check")) { $("#main").classList.add("still"); (VIEWS[(location.hash || "#/").split("?")[0]] || overview)(); } }, 200); });
  route();
}
boot();
