// GraphRAG for Ask AI: answer from the species x feature knowledge graph.
//
// Top-k retrieval returns the k most similar papers, so a question like "which species show
// syntax?" only sees the species in those k papers. The graph already links every species to
// every feature with evidence, so for these questions we:
//   1. link entities: find linguistic features and taxa mentioned in the question;
//   2. traverse: collect every graph edge that matches (feature, and taxon subtree if given);
//   3. rank: direct evidence first, then by number of papers;
//   4. ground: show each taxon with the quoted evidence and links to its papers.
// Everything here is deterministic and runs in the browser; no LLM is involved.

import { graphIndex, graphRows, label, CLASS_NAMES } from "./explore.js";

// ---- 1. entity linking ----------------------------------------------------------------------

// Question phrasing -> the annotation schema's feature names.
const FEATURE_LEXICON = [
  ["Turn-taking", /turn[- ]?taking|antiphon\w*|duet\w*|call[- ]and[- ]response|vocal exchanges?/],
  ["Reference", /referential|\breferen(ce|t)s?\b|alarm calls?|predator[- ]specific|food calls?/],
  ["Displacement", /displacement|absent (referents?|objects?)|waggle dance|distant (food|locations?)/],
  ["Syntax", /syntax|syntactic|grammar|combinatori\w*|compositional\w*|call (combinations?|sequences?)|sequence structure|word order/],
  ["Recursion", /recursi\w*|nested|hierarchical structure/],
  ["Semanticity", /semantic\w*|meaning(ful)?s?\b/],
  ["Cultural Transmission", /cultur\w*|tradition\w*|socially learn\w*|social learning|cultural transmission/],
  ["Vocal Learning", /vocal (production )?learning|song learning|learn\w* (their |new )?(songs?|calls?|vocal\w*)|imitat\w*|mimic\w*|tutor\w*/],
  ["Discreteness", /discrete\w*|call types?|repertoires?/],
  ["Individual Variation", /individual (variation|signatures?|recognition|identity|differences|distinctiveness)|signature whistles?|vocal identity|individuality/],
  ["Dialect", /dialects?|geographic(al)? variation|regional variation/],
  ["Emotion/Affect", /\bemotion\w*|\baffective\b|arousal|valence|emotional states?/],
];

// Everyday group words -> [rank, GBIF name]. Common names of individual taxa come from the graph itself.
const GROUP_WORDS = {
  bird: ["class", "Aves"], birds: ["class", "Aves"], avian: ["class", "Aves"],
  songbird: ["order", "Passeriformes"], songbirds: ["order", "Passeriformes"], passerine: ["order", "Passeriformes"], passerines: ["order", "Passeriformes"],
  mammal: ["class", "Mammalia"], mammals: ["class", "Mammalia"],
  bat: ["order", "Chiroptera"], bats: ["order", "Chiroptera"],
  whale: ["order", "Cetacea"], whales: ["order", "Cetacea"], cetacean: ["order", "Cetacea"], cetaceans: ["order", "Cetacea"],
  dolphin: ["family", "Delphinidae"], dolphins: ["family", "Delphinidae"],
  primate: ["order", "Primates"], primates: ["order", "Primates"], monkey: ["order", "Primates"], monkeys: ["order", "Primates"],
  ape: ["family", "Hominidae"], apes: ["family", "Hominidae"],
  frog: ["order", "Anura"], frogs: ["order", "Anura"], anuran: ["order", "Anura"], anurans: ["order", "Anura"],
  amphibian: ["class", "Amphibia"], amphibians: ["class", "Amphibia"],
  insect: ["class", "Insecta"], insects: ["class", "Insecta"], bee: ["family", "Apidae"], bees: ["family", "Apidae"],
  fish: ["class", "Actinopterygii"], fishes: ["class", "Actinopterygii"],
  rodent: ["order", "Rodentia"], rodents: ["order", "Rodentia"],
  elephant: ["family", "Elephantidae"], elephants: ["family", "Elephantidae"],
  carnivore: ["order", "Carnivora"], carnivores: ["order", "Carnivora"],
};
const RANK_FIELDS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"];

let TAXON_LEXICON = null;   // [{re, rank, value, text}] longest phrase first

function buildTaxonLexicon(gi) {
  const entries = new Map();   // phrase -> [rank, value]
  const add = (phrase, rank, value) => {
    const k = phrase.toLowerCase().trim();
    if (k.length < 3 || entries.has(k)) return;
    entries.set(k, [rank, value]);
  };
  for (const [w, rv] of Object.entries(GROUP_WORDS)) add(w, ...rv);
  for (const t of gi.taxa.values()) {
    if (t.name === "Homo sapiens") continue;   // "like humans" is a comparison, not a filter
    const rank = t.rank && RANK_FIELDS.includes(t.rank) ? t.rank : "species";
    if (t.common) { add(t.common, rank, t[rank] || t.name); add(t.common + "s", rank, t[rank] || t.name); }
    add(t.name, rank, t[rank] || t.name);
    for (const r of ["genus", "family", "order", "class"]) if (t[r]) add(t[r], r, t[r]);
  }
  for (const [sci, en] of Object.entries(CLASS_NAMES)) add(en, "class", sci);
  return [...entries.entries()]
    .sort((a, b) => b[0].length - a[0].length)
    .map(([text, [rank, value]]) => ({ text, rank, value, re: new RegExp(`\\b${text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i") }));
}

export function linkEntities(question) {
  const gi = graphIndex();
  if (!gi) return null;
  TAXON_LEXICON ||= buildTaxonLexicon(gi);
  const q = question.toLowerCase();
  const features = FEATURE_LEXICON.filter(([, re]) => re.test(q)).map(([f]) => f);
  let rest = q;
  const taxa = [];
  for (const e of TAXON_LEXICON) {          // longest match first; consume matched text
    if (e.re.test(rest)) {
      taxa.push(e);
      rest = rest.replace(e.re, " ");
    }
  }
  return { features, taxa };
}

// ---- 2-3. traverse and rank -------------------------------------------------------------------

const inSubtree = (t, ents) => !ents.length || ents.some((e) => t[e.rank] === e.value || t.name === e.value);

function featureView(feature, ents) {
  const rows = graphRows("species")
    .filter((r) => r.cells.has(feature) && [...r.members.values()].some((t) => inSubtree(t, ents)))
    .map((r) => {
      const papers = [...r.cells.get(feature).values()];
      const direct = papers.filter((v) => v.direct);
      return { row: r, label: label(r), papers, direct: direct.length, co: papers.length - direct.length };
    })
    .sort((a, b) => b.direct - a.direct || b.papers.length - a.papers.length || a.label.main.localeCompare(b.label.main));
  return rows;
}

function taxonView(ents) {
  const gi = graphIndex();
  const sub = new Set([...gi.taxa.values()].filter((t) => inSubtree(t, ents)).map((t) => t.key));
  const out = new Map();
  for (const e of gi.graph.edges) {
    if (!sub.has(e.taxon)) continue;
    if (!out.has(e.feature)) out.set(e.feature, new Map());
    const m = out.get(e.feature);
    for (const p of e.papers) {
      const all = [...gi.paperTaxa.get(p.paper)];
      const direct = all.every((k) => sub.has(k));
      if (!m.has(p.paper) || direct) m.set(p.paper, { paper: p.paper, direct, feature_evidence: p.feature_evidence, species_evidence: p.species_evidence });
    }
  }
  return [...out.entries()]
    .map(([feature, m]) => { const papers = [...m.values()]; const d = papers.filter((v) => v.direct).length; return { feature, papers, direct: d, co: papers.length - d }; })
    .sort((a, b) => b.direct - a.direct || b.papers.length - a.papers.length);
}

// ---- 4. render ---------------------------------------------------------------------------------

const SHOW_FIRST = 12;

/**
 * Returns {html, n} for a graph answer, or null when the question names no linked entity.
 * `cited` (optional) is the set of paper ids cited by a written answer, used to report how many
 * of the graph's results top-k retrieval reached.
 */
export function graphAnswer(question, { esc, byId, cited } = {}) {
  const ents = linkEntities(question);
  if (!ents || (!ents.features.length && !ents.taxa.length)) return null;
  const sortPapers = (ps) => [...ps].sort((a, b) => (b.direct - a.direct) || ((byId.get(b.paper)?.cited_by || 0) - (byId.get(a.paper)?.cited_by || 0)));
  const cites = (ps, k = 3) => sortPapers(ps).slice(0, k).map((v) => {
    const p = byId.get(v.paper);
    return p ? `<a class="cite-ref${v.direct ? "" : " co"}" href="#/paper/${encodeURIComponent(p.id)}" title="${esc(p.title)}${v.direct ? "" : " (co-reported)"}">${esc(String(p.year || "↗"))}</a>` : "";
  }).join("");
  const quote = (ps, key) => { const v = sortPapers(ps)[0]; return v && v[key] ? `“${esc(v[key])}”` : ""; };
  const taxaText = ents.taxa.map((e) => e.value).join(", ");
  const exploreBy = ents.taxa.length ? "species" : "order";

  // Feature questions: every taxon linked to each feature (within the taxon subtree, if one was named).
  if (ents.features.length) {
    const blocks = ents.features.map((f) => {
      const rows = featureView(f, ents.taxa);
      if (!rows.length) return `<section class="ga-block"><h3>${esc(f)}</h3><p class="muted">No taxon in this sample is linked to ${esc(f)}${taxaText ? ` within ${esc(taxaText)}` : ""}.</p></section>`;
      const nDirect = rows.filter((r) => r.direct > 0).length;
      const nPapers = new Set(rows.flatMap((r) => r.papers.map((v) => v.paper))).size;
      let reach = "";
      if (cited?.size) {
        const hit = rows.filter((r) => r.papers.some((v) => cited.has(v.paper))).length;
        reach = `<p class="ga-reach">The graph finds <strong>${rows.length}</strong> taxa; the ${cited.size} papers the written answer cites cover <strong>${hit}</strong> of them.</p>`;
      }
      const byClass = new Map();
      for (const r of rows) {
        const cls = r.row.cls || "Other";
        if (!byClass.has(cls)) byClass.set(cls, []);
        byClass.get(cls).push(r);
      }
      let i = 0;
      const groups = [...byClass.entries()].map(([cls, rs]) => `
        <div class="ga-group"><div class="ga-cls">${esc(CLASS_NAMES[cls] ? `${CLASS_NAMES[cls]} · ${cls}` : cls)}</div>
          <ul>${rs.map((r) => `<li class="${i++ >= SHOW_FIRST ? "ga-more" : ""}${r.direct ? "" : " ga-co"}">
            <a class="ga-name" href="#/explore?by=species&cell=${encodeURIComponent(`${r.row.key}|${f}`)}">${esc(r.label.main)}</a>${r.label.sci && r.label.sci !== r.label.main ? ` <span class="ga-sci">${esc(r.label.sci)}</span>` : ""}
            <span class="ga-n">${r.direct} direct${r.co ? ` · ${r.co} co-reported` : ""}</span> ${cites(r.papers)}
            <div class="ga-q">${quote(r.papers, "feature_evidence")}</div></li>`).join("")}</ul></div>`).join("");
      return `<section class="ga-block">
        <h3>${esc(f)}${taxaText ? ` <span class="muted">in ${esc(taxaText)}</span>` : ""}</h3>
        <p class="ga-sum">${rows.length} taxa linked across ${nPapers} papers; ${nDirect} with direct evidence (the paper names only that animal).</p>
        ${reach}
        <div class="ga-list${rows.length > SHOW_FIRST ? " collapsed" : ""}">${groups}</div>
        ${rows.length > SHOW_FIRST ? `<button class="linkbtn ga-toggle" type="button">Show all ${rows.length} taxa</button>` : ""}
        <p class="ga-foot"><a href="#/explore?by=${exploreBy}${ents.taxa.length ? `&q=${encodeURIComponent(ents.taxa[0].text)}` : ""}">Open in Explore →</a></p>
      </section>`;
    }).join("");
    return { html: wrap(blocks, ents, esc), n: 1 };
  }

  // Taxon-only questions: which features are reported for that group.
  const feats = taxonView(ents.taxa);
  if (!feats.length) return null;
  const items = feats.map((r) => `<li class="${r.direct ? "" : "ga-co"}">
      <span class="ga-name">${esc(r.feature)}</span> <span class="ga-n">${r.direct} direct${r.co ? ` · ${r.co} co-reported` : ""}</span> ${cites(r.papers)}
      <div class="ga-q">${quote(r.papers, "feature_evidence")}</div></li>`).join("");
  const html = `<section class="ga-block">
      <h3>Linguistic features reported for ${esc(taxaText)}</h3>
      <p class="ga-sum">${feats.length} of 12 features have at least one paper in this sample.</p>
      <div class="ga-list"><div class="ga-group"><ul>${items}</ul></div></div>
      <p class="ga-foot"><a href="#/explore?by=species&q=${encodeURIComponent(ents.taxa[0].text)}">Open in Explore →</a></p>
    </section>`;
  return { html: wrap(html, ents, esc), n: 1 };
}

function wrap(inner, ents, esc) {
  const chips = [...ents.features.map((f) => `<span class="chip">${esc(f)}</span>`), ...ents.taxa.map((e) => `<span class="chip alt">${esc(e.value)}</span>`)].join("");
  return `<div class="card graph-answer">
    <div class="ga-head"><span class="ga-kicker">From the knowledge graph</span><span class="chips">${chips}</span></div>
    ${inner}
    <p class="ga-note">Built by matching your question to graph entities and collecting every linked taxon, not just the top search results. Links come from the LLM annotations and can be wrong; each shows the quoted evidence. Faded rows and dashed years are co-reported (the paper also names other animals).</p>
  </div>`;
}

export function wireGraphAnswer(root) {
  root.querySelectorAll(".ga-toggle").forEach((b) => b.addEventListener("click", () => {
    const list = b.previousElementSibling;
    const collapsed = list.classList.toggle("collapsed");
    b.textContent = collapsed ? `Show all ${list.querySelectorAll("li").length} taxa` : "Show fewer";
  }));
}
