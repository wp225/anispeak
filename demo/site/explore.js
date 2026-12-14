// Explore: species x linguistic-feature map built from data/graph.json.
//
// Each graph edge links a taxon to a feature through papers. Links are paper-level: every
// taxon a paper names is linked to every feature it reports. A paper's link is "direct" when
// all the taxa it names fall in the same row (so the feature belongs to that row), and
// "co-reported" when it names taxa in other rows too.

const RANKS = [
  { key: "species", label: "Species" },
  { key: "genus", label: "Genus" },
  { key: "family", label: "Family" },
  { key: "order", label: "Order" },
  { key: "class", label: "Class" },
];
const SHORT = {
  "Cultural Transmission": "Cultural transmission", "Individual Variation": "Individual variation",
  "Vocal Learning": "Vocal learning", "Emotion/Affect": "Emotion / affect",
};
export const CLASS_NAMES = {
  Mammalia: "mammals", Aves: "birds", Insecta: "insects", Amphibia: "amphibians", Actinopterygii: "ray-finned fishes",
  Arachnida: "arachnids", Crocodylia: "crocodilians", Gastropoda: "snails & slugs", Malacostraca: "crustaceans",
  Squamata: "lizards & snakes", Reptilia: "reptiles",
};
// Paper-count bins -> sequential blue steps (validated as an ordinal ramp in light and dark).
const BINS = [[1, 1, "1"], [2, 3, "2–3"], [4, 7, "4–7"], [8, 15, "8–15"], [16, Infinity, "16+"]];
const ROW_LIMIT = 30;

const G = { data: null, prepared: null };

export async function loadGraph() {
  if (!G.data) G.data = await fetch("data/graph.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  return G.data;
}

// Shared with graphrag.js and the paper page.
export function graphRows(rank) {
  if (!G.data) return null;
  G.prepared ||= prepare(G.data);
  return build(G.data, rank);
}
export function graphIndex() {
  if (!G.data) return null;
  G.prepared ||= prepare(G.data);
  return { graph: G.data, ...G.prepared };
}
export const speciesRowKey = (t) => groupOf(t, "species").key;

function prepare(graph) {
  const taxa = new Map(graph.taxa.map((t) => [t.key, t]));
  const paperTaxa = new Map();              // paper -> Set(taxon key)
  for (const e of graph.edges) for (const p of e.papers) {
    if (!paperTaxa.has(p.paper)) paperTaxa.set(p.paper, new Set());
    paperTaxa.get(p.paper).add(e.taxon);
  }
  return { taxa, paperTaxa };
}

function groupOf(t, rank) {
  if (t[rank]) return { key: t[rank], coarse: false };
  return { key: t.name, coarse: true };     // taxon is above this rank (e.g. "Chiroptera" when grouping by family)
}

function build(graph, rank) {
  const { taxa, paperTaxa } = G.prepared;
  const rows = new Map();
  const ensure = (t) => {
    const g = groupOf(t, rank);
    if (!rows.has(g.key)) rows.set(g.key, { key: g.key, coarse: g.coarse, rank: g.coarse ? t.rank : rank, cls: t.class, members: new Map(), cells: new Map(), papers: new Set() });
    const row = rows.get(g.key);
    row.members.set(t.key, t);
    return row;
  };
  const rowKeyOf = new Map();
  for (const t of taxa.values()) rowKeyOf.set(t.key, ensure(t).key);

  for (const e of graph.edges) {
    const t = taxa.get(e.taxon);
    const row = rows.get(rowKeyOf.get(t.key));
    if (!row.cells.has(e.feature)) row.cells.set(e.feature, new Map());
    const cell = row.cells.get(e.feature);
    for (const p of e.papers) {
      row.papers.add(p.paper);
      const rowsInPaper = new Set([...paperTaxa.get(p.paper)].map((k) => rowKeyOf.get(k)));
      const prev = cell.get(p.paper);
      const names = prev ? prev.names : new Set();
      names.add(t.common || t.name);
      cell.set(p.paper, {
        paper: p.paper, direct: rowsInPaper.size === 1,
        others: [...paperTaxa.get(p.paper)].filter((k) => rowKeyOf.get(k) !== row.key).map((k) => taxa.get(k)),
        species_evidence: prev?.species_evidence || p.species_evidence, feature_evidence: p.feature_evidence, names,
      });
    }
  }
  return [...rows.values()];
}

export function label(row) {
  const ts = [...row.members.values()];
  if (row.rank === "species" && !row.coarse) {
    const common = ts.map((t) => t.common).find((c) => c && c.toLowerCase() !== row.key.toLowerCase());
    return { main: common ? cap(common) : row.key, sci: row.key };
  }
  const rankWord = row.coarse ? ` (${row.rank})` : "";
  const cls = row.rank === "class" ? CLASS_NAMES[row.key] : null;
  return { main: row.key + rankWord, sci: cls ? cap(cls) : ts.length > 1 ? `${ts.length} taxa` : (ts[0].common && ts[0].common.toLowerCase() !== row.key.toLowerCase() ? cap(ts[0].common) : "") };
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function count(cell, mode) {
  if (!cell) return { n: 0, direct: 0, co: 0 };
  let direct = 0;
  for (const v of cell.values()) if (v.direct) direct++;
  return { n: mode === "direct" ? direct : cell.size, direct, co: cell.size - direct };
}
const binOf = (n) => (n <= 0 ? -1 : BINS.findIndex(([lo, hi]) => n >= lo && n <= hi));

// ---------- render ----------

export function renderExplore(app, params, ctx) {
  const { esc, byId } = ctx;
  const graph = G.data;
  if (!graph) {
    app.innerHTML = `<div class="card empty"><p><strong>The knowledge graph isn't available.</strong></p><p class="muted">data/graph.json is missing. Build it with demo/build/build_species_graph.py.</p></div>`;
    return;
  }
  G.prepared ||= prepare(graph);
  const st = {
    by: RANKS.some((r) => r.key === params.get("by")) ? params.get("by") : "order",
    count: params.get("count") === "direct" ? "direct" : "all",
    q: params.get("q") || "",
    all: params.get("all") === "1",
    cell: params.get("cell") || "",
  };
  const features = graph.features.map((f) => f.name);
  const rows = build(graph, st.by);

  // Distinct papers behind a row (a paper reporting three features counts once).
  const nPapers = (r) => {
    const ids = new Set();
    for (const f of features) for (const v of r.cells.get(f)?.values() || []) if (st.count === "all" || v.direct) ids.add(v.paper);
    return ids.size;
  };
  const sortKey = (r) => -nPapers(r);
  const q = st.q.trim().toLowerCase();
  const visible = rows
    .filter((r) => !q || [r.key, r.cls, CLASS_NAMES[r.cls], ...[...r.members.values()].flatMap((t) => [t.name, t.common, t.family, t.order])].some((s) => s && String(s).toLowerCase().includes(q)))
    .filter((r) => features.some((f) => count(r.cells.get(f), st.count).n > 0))
    .sort((a, b) => sortKey(a) - sortKey(b) || a.key.localeCompare(b.key));
  const shown = st.all ? visible : visible.slice(0, ROW_LIMIT);

  const filled = shown.reduce((s, r) => s + features.filter((f) => count(r.cells.get(f), st.count).n > 0).length, 0);
  const total = shown.length * features.length;
  const source = graph.source === "dev-fixture" ? `<div class="banner warn">Built from test data, not real annotations.</div>` : "";

  const set = (patch) => {
    const p = new URLSearchParams();
    const next = { ...st, ...patch };
    if (next.by !== "order") p.set("by", next.by);
    if (next.count !== "all") p.set("count", next.count);
    if (next.q) p.set("q", next.q);
    if (next.all) p.set("all", "1");
    if (next.cell) p.set("cell", next.cell);
    history.replaceState(null, "", `#/explore${p.toString() ? "?" + p : ""}`);
    renderExplore(app, p, ctx);
  };

  const head = features.map((f) => `<th scope="col" class="fcol" title="${esc(f)}"><span>${esc(SHORT[f] || f)}</span></th>`).join("");
  const body = shown.map((r) => {
    const l = label(r);
    const n = nPapers(r);
    const cells = features.map((f) => {
      const c = count(r.cells.get(f), st.count);
      const b = binOf(c.n);
      const id = `${r.key}|${f}`;
      const sel = st.cell === id ? " sel" : "";
      const coOnly = st.count === "all" && c.n > 0 && c.direct === 0 ? " co" : "";
      const tip = c.n ? `${l.main} × ${f}: ${c.direct} direct, ${c.co} co-reported` : `${l.main} × ${f}: no papers in this sample`;
      return `<td><button class="hm b${b}${coOnly}${sel}" data-cell="${esc(id)}" data-tip="${esc(tip)}" aria-label="${esc(tip)}"${c.n ? "" : " disabled"}></button></td>`;
    }).join("");
    return `<tr><th scope="row" class="rlab"><span class="rmain">${esc(l.main)}</span>${l.sci ? `<span class="rsci${r.rank === "species" && !r.coarse ? " it" : ""}">${esc(l.sci)}</span>` : ""}</th><td class="rn">${n}</td>${cells}</tr>`;
  }).join("");

  app.innerHTML = `
    <section class="page-header">
      <h1>Explore: species × linguistic features</h1>
      <p class="muted">Which language-like features have been reported in which animals, across ${graph.n_papers_in_graph} papers in this sample. Species come from the production LLM annotations, resolved to the GBIF taxonomy. Click a cell to see the papers and the evidence quoted for each link.</p>
    </section>
    ${source}
    <div class="ex-controls card">
      <div class="seg" role="group" aria-label="Group rows by">${RANKS.map((r) => `<button class="btn sm${st.by === r.key ? " active" : ""}" data-by="${r.key}">${r.label}</button>`).join("")}</div>
      <div class="seg" role="group" aria-label="Which links to count">
        <button class="btn sm${st.count === "all" ? " active" : ""}" data-count="all" title="Every paper that names the taxon and reports the feature">All links</button>
        <button class="btn sm${st.count === "direct" ? " active" : ""}" data-count="direct" title="Only papers whose taxa all fall in this row">Direct only</button>
      </div>
      <input id="exq" class="input" type="search" placeholder="Filter rows (e.g. bats, Passeriformes, birds)" value="${esc(st.q)}" aria-label="Filter rows" />
    </div>
    <div class="ex-legend" aria-label="Legend">
      <span class="muted">Papers per cell:</span>
      ${BINS.map(([, , t], i) => `<span class="lg"><i class="hm b${i}"></i>${t}</span>`).join("")}
      <span class="lg"><i class="hm b-1"></i>none in this sample</span>
      ${st.count === "all" ? `<span class="lg"><i class="hm b1 co"></i>only co-reported</span>` : ""}
    </div>
    <div class="ex-layout">
      <div class="card ex-matrix">
        ${shown.length ? `<div class="hm-scroll"><table class="heat">
          <thead><tr><th class="rlab corner" scope="col">${esc(RANKS.find((r) => r.key === st.by).label)}</th><th class="rn" scope="col" title="Papers linking this row to any feature">Papers</th>${head}</tr></thead>
          <tbody>${body}</tbody></table></div>
          <p class="muted small ex-foot">${filled} of ${total} cells shown have evidence. An empty cell means no paper in this ${byId.size}-paper sample links them, not that the feature is absent in that animal.
          ${visible.length > shown.length ? `<button class="linkbtn" id="showAll">Show all ${visible.length} rows</button>` : st.all && visible.length > ROW_LIMIT ? `<button class="linkbtn" id="showTop">Show top ${ROW_LIMIT}</button>` : ""}</p>`
          : `<p class="muted">No rows match “${esc(st.q)}”.</p>`}
      </div>
      <aside class="card ex-detail" id="exDetail" aria-live="polite">${detail(st, rows, ctx)}</aside>
    </div>
    <div class="hm-tip" id="hmTip" role="tooltip" hidden></div>`;

  document.title = "Explore · AniSpeakArchive Demo";
  app.querySelectorAll("[data-by]").forEach((b) => b.addEventListener("click", () => set({ by: b.dataset.by, cell: "" })));
  app.querySelectorAll("[data-count]").forEach((b) => b.addEventListener("click", () => set({ count: b.dataset.count })));
  app.querySelector("#showAll")?.addEventListener("click", () => set({ all: true }));
  app.querySelector("#showTop")?.addEventListener("click", () => set({ all: false }));
  const qi = app.querySelector("#exq");
  let t;
  qi.addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => { set({ q: qi.value, cell: "" }); const n = app.querySelector("#exq"); n.focus(); n.setSelectionRange(n.value.length, n.value.length); }, 250); });

  const tip = app.querySelector("#hmTip");
  app.querySelectorAll("button.hm").forEach((b) => {
    b.addEventListener("click", () => { set({ cell: b.dataset.cell }); if (matchMedia("(max-width: 900px)").matches) app.querySelector("#exDetail").scrollIntoView({ behavior: "smooth" }); });
    b.addEventListener("mouseenter", () => { tip.textContent = b.dataset.tip; tip.hidden = false; });
    b.addEventListener("mousemove", (ev) => { tip.style.left = `${ev.clientX + 14}px`; tip.style.top = `${ev.clientY + 14}px`; });
    b.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
  app.querySelector("#exDetail").addEventListener("click", (ev) => { if (ev.target.id === "exClose") set({ cell: "" }); });
}

function detail(st, rows, { esc, byId }) {
  if (!st.cell) {
    return `<h2>How to read this</h2>
      <ul class="ex-help">
        <li><strong>Rows</strong> are animals, grouped at the rank you pick. <strong>Columns</strong> are the linguistic features the annotation model tags (Hockett-style design features).</li>
        <li>A <strong>direct</strong> link means every animal the paper names falls in that row. A <strong>co-reported</strong> link means the paper also names animals in other rows, so the feature may belong to one of those instead.</li>
        <li>Grouping coarser (order, class) turns many co-reported links into direct ones.</li>
        <li>Empty cells are gaps in this sample, which can point to under-studied combinations.</li>
      </ul>`;
  }
  const [rk, f] = st.cell.split("|");
  const row = rows.find((r) => r.key === rk);
  const cell = row?.cells.get(f);
  if (!cell) return `<p class="muted">Nothing here. Pick a coloured cell.</p>`;
  const l = label(row);
  const list = [...cell.values()]
    .filter((v) => st.count === "all" || v.direct)
    .sort((a, b) => (b.direct - a.direct) || ((byId.get(b.paper)?.cited_by || 0) - (byId.get(a.paper)?.cited_by || 0)));
  const nd = list.filter((v) => v.direct).length;
  const items = list.map((v) => {
    const p = byId.get(v.paper);
    if (!p) return "";
    const others = v.others.slice(0, 4).map((t) => t.common || t.name);
    return `<li class="ev${v.direct ? "" : " ev-co"}">
      <a class="ev-title" href="#/paper/${esc(p.id)}">${esc(p.title)}</a>
      <div class="muted small">${[p.year, p.venue].filter(Boolean).map(esc).join(" · ")}${v.direct ? "" : ` · <span class="badge">co-reported</span>`}</div>
      <div class="q"><span class="ql">Feature</span>“${esc(v.feature_evidence || "—")}”</div>
      <div class="q"><span class="ql">Animal</span>“${esc(v.species_evidence || [...v.names].join(", "))}”</div>
      ${v.direct ? "" : `<div class="muted small">Also names: ${esc(others.join(", "))}${v.others.length > 4 ? ` and ${v.others.length - 4} more` : ""}</div>`}
    </li>`;
  }).join("");
  return `<div class="ex-dhead"><h2>${esc(l.main)} × ${esc(f)}</h2><button class="btn sm" id="exClose" aria-label="Close">✕</button></div>
    ${l.sci ? `<p class="muted small" style="margin-top:-6px">${esc(l.sci)}</p>` : ""}
    <p class="small"><a href="#/lineage?only=0&by=${esc(st.by)}&th=${encodeURIComponent(st.cell)}">See how these claims developed over time →</a></p>
    <p class="small">${list.length} paper${list.length === 1 ? "" : "s"}: ${nd} direct${st.count === "all" ? `, ${list.length - nd} co-reported` : ""}. Quotes are the evidence the annotation model gave.</p>
    <ul class="evlist">${items}</ul>`;
}
