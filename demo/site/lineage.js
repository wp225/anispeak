// Lineage: how a claim about one phenomenon in one animal developed over time.
//
// data/lineage.json holds stance-tagged claims extracted by the LLM from abstracts
// (pipeline_scripts/extract_claims.py) plus the citation links between those papers.
// A thread is (phenomenon x taxon group). Each claim is a node on a timeline, in the lane
// of its stance; an arrow runs from a cited paper to the later paper that cites it inside
// the same thread. Arrow type is inferred: same stance = "builds on", opposite = "disputes".

import { CLASS_NAMES } from "./explore.js";

const RANKS = [
  { key: "species", label: "Species" },
  { key: "genus", label: "Genus" },
  { key: "family", label: "Family" },
  { key: "order", label: "Order" },
  { key: "class", label: "Class" },
];
// Diverging: two validated poles + a neutral grey for the middle stances.
// Stance is also encoded by lane and by marker shape, never by colour alone.
export const STANCE = {
  supports: { label: "Supports", short: "supports", pol: 1, color: "var(--st-sup)", glyph: "●" },
  qualifies: { label: "Qualifies", short: "qualifies", pol: 0, color: "var(--st-mid)", glyph: "◐" },
  inconclusive: { label: "Inconclusive", short: "inconclusive", pol: 0, color: "var(--st-mid)", glyph: "○" },
  refutes: { label: "Refutes", short: "refutes", pol: -1, color: "var(--st-ref)", glyph: "◆" },
};
const ORDER = ["supports", "qualifies", "inconclusive", "refutes"];
const EDGE = {
  builds: { label: "builds on", cls: "e-builds" },
  responds: { label: "responds to", cls: "e-resp" },
  disputes: { label: "disputes", cls: "e-disp" },
};
const LIST_LIMIT = 60;

const L = { data: null, taxa: null };

export async function loadLineage() {
  if (L.data === null) {
    L.data = await fetch("data/lineage.json").then((r) => (r.ok ? r.json() : false)).catch(() => false);
    if (L.data) L.taxa = new Map(L.data.taxa.map((t) => [t.key, t]));
  }
  return L.data || null;
}

const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const rowKey = (t, rank) => t[rank] || t.name;

function rowLabel(key, rank, members) {
  if (rank === "species") {
    const t = members.find((m) => (m.species || m.name) === key) || members[0];
    if (!t.species) return { main: `${key} (${t.rank})`, sci: t.common && t.common.toLowerCase() !== key.toLowerCase() ? cap(t.common) : "" };
    const common = t.common && t.common.toLowerCase() !== key.toLowerCase() ? cap(t.common) : null;
    return { main: common || key, sci: common ? key : "" };
  }
  const t = members[0];
  const coarse = !t[rank];
  return { main: key + (coarse ? ` (${t.rank})` : ""), sci: (rank === "order" || rank === "class") && CLASS_NAMES[t.class] ? cap(CLASS_NAMES[t.class]) : members.length > 1 ? `${members.length} taxa` : cap(t.common || "") };
}

// Threads for the chosen rank: Map(id -> thread)
function threads(rank, bg) {
  const out = new Map();
  for (const c of L.data.claims) {
    if (!bg && c.b === "background") continue;
    const t = L.taxa.get(c.t);
    if (!t) continue;
    const rk = rowKey(t, rank);
    const id = `${rk}|${c.f}`;
    if (!out.has(id)) out.set(id, { id, rk, f: c.f, nodes: [], members: new Map() });
    const th = out.get(id);
    th.members.set(t.key, t);
    th.nodes.push({ ...c, id: `${c.p}:${c.t}`, taxon: t });
  }
  for (const th of out.values()) finish(th, rank);
  return out;
}

function finish(th, rank) {
  th.nodes.sort((a, b) => (a.y || 0) - (b.y || 0) || a.p.localeCompare(b.p));
  th.label = rowLabel(th.rk, rank, [...th.members.values()]);
  th.n = Object.fromEntries(ORDER.map((s) => [s, th.nodes.filter((n) => n.s === s).length]));
  th.papers = new Set(th.nodes.map((n) => n.p)).size;
  th.y0 = th.nodes[0]?.y; th.y1 = th.nodes[th.nodes.length - 1]?.y;
  // Polarity changes in time order, ignoring neutral stances.
  let prev = 0; th.flips = 0;
  for (const n of th.nodes) { const p = STANCE[n.s].pol; if (p && prev && p !== prev) th.flips++; if (p) prev = p; }
  th.contested = th.n.supports > 0 && (th.n.refutes > 0 || th.n.qualifies > 0);
  // Citation edges inside the thread: from cited (earlier) to citing (later).
  const byPaper = new Map();
  for (const n of th.nodes) { if (!byPaper.has(n.p)) byPaper.set(n.p, []); byPaper.get(n.p).push(n); }
  th.edges = [];
  for (const n of th.nodes) for (const cited of L.data.cites[n.p] || []) for (const a of byPaper.get(cited) || []) {
    const pa = STANCE[a.s].pol, pb = STANCE[n.s].pol;
    const kind = a.s === n.s ? "builds" : pa && pb && pa !== pb ? "disputes" : "responds";
    th.edges.push({ from: a, to: n, kind });
  }
}

const score = (th) => (th.contested ? 1000 : 0) + th.flips * 100 + th.papers;

// ---------- render ----------

export function renderLineage(app, params, ctx) {
  const { esc, byId } = ctx;
  if (!L.data) {
    app.innerHTML = `<section class="page-header"><h1>Lineage</h1></section>
      <div class="card empty"><p><strong>Claim data hasn't been built yet.</strong></p>
      <p class="muted">Run <code>pipeline_scripts/extract_claims.py</code> on the server, then <code>demo/build/build_lineage.py</code> to create <code>data/lineage.json</code>.</p></div>`;
    document.title = "Lineage · AniSpeakArchive Demo";
    return;
  }
  const st = {
    by: RANKS.some((r) => r.key === params.get("by")) ? params.get("by") : "species",
    f: params.get("f") || "",
    q: params.get("q") || "",
    only: params.get("only") !== "0",      // contested only (default on)
    bg: params.get("bg") === "1",
    th: params.get("th") || "",
    all: params.get("all") === "1",
  };
  const all = threads(st.by, st.bg);
  const features = [...new Set(L.data.claims.map((c) => c.f))].sort();
  const q = st.q.trim().toLowerCase();
  const list = [...all.values()]
    .filter((th) => th.papers >= 2)
    .filter((th) => !st.only || th.contested)
    .filter((th) => !st.f || th.f === st.f)
    .filter((th) => !q || [th.rk, th.f, th.label.main, th.label.sci, ...[...th.members.values()].flatMap((t) => [t.name, t.common, t.family, t.order, t.class, CLASS_NAMES[t.class]])].some((s) => s && String(s).toLowerCase().includes(q)))
    .sort((a, b) => score(b) - score(a) || a.label.main.localeCompare(b.label.main));
  const shown = st.all ? list : list.slice(0, LIST_LIMIT);
  const sel = all.get(st.th) || (st.th ? null : shown[0]) || null;
  const nContested = [...all.values()].filter((th) => th.papers >= 2 && th.contested).length;

  const set = (patch) => {
    const next = { ...st, ...patch };
    const p = new URLSearchParams();
    if (next.by !== "species") p.set("by", next.by);
    if (next.f) p.set("f", next.f);
    if (next.q) p.set("q", next.q);
    if (!next.only) p.set("only", "0");
    if (next.bg) p.set("bg", "1");
    if (next.all) p.set("all", "1");
    if (next.th) p.set("th", next.th);
    history.replaceState(null, "", `#/lineage${p.toString() ? "?" + p : ""}`);
    renderLineage(app, p, ctx);
  };

  const fixture = L.data.source === "dev-fixture" ? `<div class="banner warn">Built from test data, not real claim extraction. Stances here are random.</div>` : "";
  const strip = (th) => th.nodes.slice(0, 18).map((n) => `<i class="sg s-${n.s}" title="${n.y || "?"}: ${STANCE[n.s].short}"></i>`).join("") + (th.nodes.length > 18 ? `<span class="muted">+${th.nodes.length - 18}</span>` : "");
  const counts = (th) => ORDER.filter((s) => th.n[s]).map((s) => `${th.n[s]} ${STANCE[s].short}`).join(" · ");
  const items = shown.map((th) => `<li><button class="ln-item${sel && sel.id === th.id ? " sel" : ""}" data-th="${esc(th.id)}">
      <span class="ln-name">${esc(th.label.main)} <span class="muted">×</span> ${esc(th.f)}</span>
      <span class="ln-meta">${th.papers} papers · ${th.y0 === th.y1 ? th.y0 : `${th.y0}–${th.y1}`}${th.flips ? ` · ${th.flips} reversal${th.flips > 1 ? "s" : ""}` : ""}</span>
      <span class="ln-strip" aria-label="${esc(counts(th))}">${strip(th)}</span>
    </button></li>`).join("");

  app.innerHTML = `
    <section class="page-header">
      <h1>Lineage: how claims developed</h1>
      <p class="muted">Follow one phenomenon in one animal through time: who claimed it, who disputed it, and who they cited. Each paper's stance was extracted by an LLM from its abstract, with a quote you can check.</p>
    </section>
    ${fixture}
    <div class="ex-controls card">
      <div class="seg" role="group" aria-label="Group animals by">${RANKS.map((r) => `<button class="btn sm${st.by === r.key ? " active" : ""}" data-by="${r.key}">${r.label}</button>`).join("")}</div>
      <div class="seg" role="group" aria-label="Which threads">
        <button class="btn sm${st.only ? " active" : ""}" data-only="1" title="Threads with both supporting and refuting or qualifying papers">Contested (${nContested})</button>
        <button class="btn sm${!st.only ? " active" : ""}" data-only="0">All threads</button>
      </div>
      <select id="lnf" class="input sel" aria-label="Phenomenon"><option value="">All phenomena</option>${features.map((f) => `<option${f === st.f ? " selected" : ""}>${esc(f)}</option>`).join("")}</select>
      <input id="lnq" class="input" type="search" placeholder="Filter animals (e.g. chimpanzee, bats, Passeriformes)" value="${esc(st.q)}" aria-label="Filter animals" />
      <label class="chk"><input type="checkbox" id="lnbg"${st.bg ? " checked" : ""}> Include background mentions</label>
    </div>
    <div class="ln-layout">
      <aside class="card ln-list" aria-label="Threads">
        <p class="muted small ln-count">${list.length} thread${list.length === 1 ? "" : "s"}, most contested first</p>
        ${shown.length ? `<ul>${items}</ul>${list.length > shown.length ? `<button class="linkbtn" id="lnAll">Show all ${list.length}</button>` : ""}` : `<p class="muted">No threads match. Try “All threads” or a coarser rank.</p>`}
      </aside>
      <div class="ln-main">${sel ? view(sel, st, ctx) : `<div class="card empty"><p class="muted">${st.th ? `No stance-tagged claims for ${esc(st.th.replace("|", " × "))} in this sample yet.` : "Pick a thread on the left."}</p></div>`}</div>
    </div>
    <div class="hm-tip" id="lnTip" role="tooltip" hidden></div>`;
  document.title = "Lineage · AniSpeakArchive Demo";

  app.querySelectorAll("[data-by]").forEach((b) => b.addEventListener("click", () => set({ by: b.dataset.by, th: "" })));
  app.querySelectorAll("[data-only]").forEach((b) => b.addEventListener("click", () => set({ only: b.dataset.only === "1", th: "" })));
  app.querySelector("#lnf").addEventListener("change", (e) => set({ f: e.target.value, th: "" }));
  app.querySelector("#lnbg").addEventListener("change", (e) => set({ bg: e.target.checked }));
  app.querySelector("#lnAll")?.addEventListener("click", () => set({ all: true }));
  app.querySelectorAll("[data-th]").forEach((b) => b.addEventListener("click", () => {
    set({ th: b.dataset.th });
    if (matchMedia("(max-width: 900px)").matches) app.querySelector(".ln-main").scrollIntoView({ behavior: "smooth" });
  }));
  const qi = app.querySelector("#lnq");
  let t;
  qi.addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => { set({ q: qi.value, th: "" }); const n = app.querySelector("#lnq"); n.focus(); n.setSelectionRange(n.value.length, n.value.length); }, 250); });
  if (sel) wire(app, sel, ctx);
}

// ---------- one thread ----------

function view(th, st, { esc, byId }) {
  const lanes = ORDER.filter((s) => s === "supports" || s === "refutes" || th.n[s]);
  const legendEdges = [...new Set(th.edges.map((e) => e.kind))];
  const first = (n) => byId.get(n.p);
  const author = (p) => (p?.authors?.[0] ? p.authors[0].split(" ").slice(-1)[0] + (p.n_authors > 1 ? " et al." : "") : "");
  const rows = th.nodes.map((n) => {
    const p = first(n);
    const cites = th.edges.filter((e) => e.to === n).map((e) => `${EDGE[e.kind].label} ${author(first(e.from))} ${e.from.y}`);
    const citedBy = th.edges.filter((e) => e.from === n).map((e) => `${author(first(e.to))} ${e.to.y}`);
    return `<li class="ln-ev" id="ev-${esc(n.id)}" data-node="${esc(n.id)}">
      <div class="ln-evh"><span class="yr">${n.y || "?"}</span><span class="stb s-${n.s}"><i class="sg s-${n.s}"></i>${STANCE[n.s].label}</span>${n.b !== "own_evidence" ? `<span class="badge">${n.b === "synthesis" ? "review / theory" : "background"}</span>` : ""}${th.members.size > 1 ? `<span class="muted small">${esc(cap(n.taxon.common || n.taxon.name))}</span>` : ""}</div>
      ${p ? `<a class="ev-title" href="#/paper/${esc(p.id)}">${esc(p.title)}</a><div class="muted small">${esc([author(p), p.venue].filter(Boolean).join(" · "))}</div>` : ""}
      ${n.c ? `<p class="ln-claim">${esc(n.c)}</p>` : ""}
      ${n.q ? `<div class="q"><span class="ql">Quote</span>“${esc(n.q)}”</div>` : ""}
      ${cites.length ? `<div class="muted small">↳ ${esc(cites.join("; "))}</div>` : ""}
      ${citedBy.length ? `<div class="muted small">Cited here by ${esc(citedBy.join(", "))}</div>` : ""}
    </li>`;
  }).join("");
  const sum = ORDER.filter((s) => th.n[s]).map((s) => `${th.n[s]} ${STANCE[s].short}`).join(", ");
  return `<div class="card ln-chart">
      <div class="ex-dhead"><h2>${esc(th.label.main)} × ${esc(th.f)}</h2></div>
      ${th.label.sci ? `<p class="muted small ln-sci">${esc(th.label.sci)}</p>` : ""}
      <p class="small">${th.nodes.length} claim${th.nodes.length === 1 ? "" : "s"} from ${th.papers} paper${th.papers === 1 ? "" : "s"} (${sum}), ${th.y0}–${th.y1}. ${th.edges.length} citation link${th.edges.length === 1 ? "" : "s"} inside this thread.</p>
      <div class="ln-svgwrap" data-lanes="${lanes.join(",")}"></div>
      <div class="ex-legend ln-legend">
        ${lanes.map((s) => `<span class="lg"><i class="sg s-${s}"></i>${STANCE[s].label}</span>`).join("")}
        ${legendEdges.map((k) => `<span class="lg"><svg width="26" height="8" aria-hidden="true"><line x1="1" y1="4" x2="25" y2="4" class="${EDGE[k].cls}"/></svg>${EDGE[k].label}</span>`).join("")}
      </div>
      <p class="muted small ln-note">Stances come from the LLM reading each abstract. Arrows run from a paper to a later one in this thread that cites it. “Disputes” is inferred from opposite stances, not stated by the authors.</p>
    </div>
    <div class="card ln-papers"><h2>Papers in order</h2><ol class="evlist">${rows}</ol></div>`;
}

function wire(app, th, ctx) {
  const wrap = app.querySelector(".ln-svgwrap");
  const draw = () => { wrap.innerHTML = svg(th, wrap.dataset.lanes.split(","), wrap.clientWidth || 640, ctx); hook(); };
  const tip = app.querySelector("#lnTip");
  const hook = () => {
    wrap.querySelectorAll("[data-node]").forEach((g) => {
      const id = g.dataset.node;
      const n = th.nodes.find((x) => x.id === id);
      const p = ctx.byId.get(n.p);
      const text = `${n.y}: ${STANCE[n.s].label}. ${n.c || ""}${p ? `\n${p.title}` : ""}`;
      const focus = (on) => {
        wrap.classList.toggle("focus", on);
        wrap.querySelectorAll(`[data-a="${CSS.escape(id)}"],[data-b="${CSS.escape(id)}"]`).forEach((e) => e.classList.toggle("hi", on));
        g.classList.toggle("hi", on);
      };
      g.addEventListener("mouseenter", () => { tip.textContent = text; tip.hidden = false; focus(true); });
      g.addEventListener("mousemove", (ev) => { tip.style.left = `${ev.clientX + 14}px`; tip.style.top = `${ev.clientY + 14}px`; });
      g.addEventListener("mouseleave", () => { tip.hidden = true; focus(false); });
      const go = () => {
        const el = app.querySelector(`#ev-${CSS.escape(id)}`);
        app.querySelectorAll(".ln-ev.sel").forEach((x) => x.classList.remove("sel"));
        el?.classList.add("sel");
        el?.scrollIntoView({ behavior: "smooth", block: "center" });
      };
      g.addEventListener("click", go);
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
    });
  };
  draw();
  let rt;
  const ro = new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(() => { if (document.body.contains(wrap)) draw(); else ro.disconnect(); }, 120); });
  ro.observe(wrap);
}

function niceStep(span, maxTicks) {
  for (const s of [1, 2, 5, 10, 20, 25, 50]) if (span / s <= maxTicks) return s;
  return 100;
}

function svg(th, lanes, width, { esc }) {
  // Below ~560px the timeline keeps a readable width and scrolls sideways in its card.
  const W = Math.max(560, width);
  const LANE = 66, PADL = 108, PADR = 22, TOP = 12, AXIS = 28, R = 7;
  const H = TOP + lanes.length * LANE + AXIS;
  let y0 = th.y0 || 2000, y1 = th.y1 || y0;
  if (y1 - y0 < 4) { const pad = Math.ceil((4 - (y1 - y0)) / 2); y0 -= pad; y1 += pad; }
  y0 -= 0.5; y1 += 0.5;
  const x = (y) => PADL + ((y - y0) / (y1 - y0)) * (W - PADL - PADR);
  const laneY = (s) => TOP + lanes.indexOf(s) * LANE + LANE / 2;

  // Position nodes; same lane + same year stack vertically, then spread sideways.
  const slot = new Map();
  const pos = new Map();
  const OFF = [0, -17, 17, -34 + 8, 34 - 8];
  for (const n of th.nodes) {
    const k = `${n.s}|${n.y}`;
    const i = slot.get(k) || 0;
    slot.set(k, i + 1);
    const dy = OFF[i % OFF.length];
    const dx = Math.floor(i / OFF.length) * 11;
    pos.set(n.id, { x: x(n.y || y0) + dx, y: laneY(n.s) + dy });
  }

  const step = niceStep(Math.ceil(y1 - y0), Math.max(3, Math.floor((W - PADL - PADR) / 56)));
  const ticks = [];
  for (let t = Math.ceil(y0 / step) * step; t <= y1; t += step) ticks.push(t);
  const grid = ticks.map((t) => `<line class="ln-grid" x1="${x(t)}" x2="${x(t)}" y1="${TOP}" y2="${H - AXIS}"/><text class="ln-tick" x="${x(t)}" y="${H - AXIS + 17}" text-anchor="middle">${t}</text>`).join("");
  const laneEls = lanes.map((s, i) => `<line class="ln-lane" x1="${PADL - 6}" x2="${W - PADR}" y1="${TOP + (i + 1) * LANE}" y2="${TOP + (i + 1) * LANE}"/>
    <text class="ln-lab" x="${PADL - 14}" y="${laneY(s) + 4}" text-anchor="end">${STANCE[s].label}</text>`).join("");

  const edges = th.edges.map((e) => {
    const a = pos.get(e.from.id), b = pos.get(e.to.id);
    const dx = b.x - a.x;
    let d;
    if (Math.abs(a.y - b.y) < 1) {
      const lift = Math.min(34, 12 + Math.abs(dx) * 0.15);
      d = `M${a.x + R},${a.y} C${a.x + dx * 0.3},${a.y - lift} ${b.x - dx * 0.3},${b.y - lift} ${b.x - R - 2},${b.y}`;
    } else {
      const sx = a.x + (dx >= 0 ? R : -R) * 0.6, ex = b.x - (dx >= 0 ? R + 2 : -(R + 2)) * 0.6;
      const sy = a.y + (b.y > a.y ? R * 0.8 : -R * 0.8), ey = b.y + (b.y > a.y ? -(R + 2) * 0.8 : (R + 2) * 0.8);
      d = `M${sx},${sy} C${sx + dx * 0.45},${sy} ${ex - dx * 0.45},${ey} ${ex},${ey}`;
    }
    return `<path class="ln-edge ${EDGE[e.kind].cls}" d="${d}" data-a="${esc(e.from.id)}" data-b="${esc(e.to.id)}" marker-end="url(#ah-${e.kind})"><title>${esc(`${e.to.y} ${EDGE[e.kind].label} ${e.from.y}`)}</title></path>`;
  }).join("");

  const mark = (n) => {
    const { x: cx, y: cy } = pos.get(n.id);
    const s = n.s;
    let shape;
    if (s === "refutes") shape = `<rect class="m s-${s}" x="${cx - R + 0.5}" y="${cy - R + 0.5}" width="${2 * R - 1}" height="${2 * R - 1}" transform="rotate(45 ${cx} ${cy})"/>`;
    else if (s === "qualifies") shape = `<circle class="m-ring s-${s}" cx="${cx}" cy="${cy}" r="${R - 0.75}"/><path class="m s-${s}" d="M${cx},${cy - R + 0.75} A${R - 0.75},${R - 0.75} 0 0 0 ${cx},${cy + R - 0.75} Z"/>`;
    else if (s === "inconclusive") shape = `<circle class="m-ring s-${s}" cx="${cx}" cy="${cy}" r="${R - 0.75}"/>`;
    else shape = `<circle class="m s-${s}" cx="${cx}" cy="${cy}" r="${R}"/>`;
    const lab = `${n.y}, ${STANCE[s].label}${n.c ? `: ${n.c}` : ""}`;
    return `<g class="ln-node${n.b === "background" ? " bgm" : ""}" data-node="${esc(n.id)}" tabindex="0" role="button" aria-label="${esc(lab)}"><circle class="hit" cx="${cx}" cy="${cy}" r="${R + 7}"/>${shape}</g>`;
  };

  const arrow = (k) => `<marker id="ah-${k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ah ${EDGE[k].cls}"/></marker>`;
  return `<svg class="ln-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(`Timeline of ${th.nodes.length} claims about ${th.f} in ${th.label.main}, ${th.y0} to ${th.y1}`)}">
    <defs>${Object.keys(EDGE).map(arrow).join("")}</defs>
    ${laneEls}${grid}${edges}${th.nodes.map(mark).join("")}</svg>`;
}

// Claims for one paper, for the paper page.
export function claimsFor(pid) {
  if (!L.data) return [];
  return L.data.claims.filter((c) => c.p === pid).map((c) => ({ ...c, taxon: L.taxa.get(c.t) }));
}
