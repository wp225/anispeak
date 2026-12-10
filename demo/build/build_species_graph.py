"""Build the species x linguistic-feature graph for the demo.

Input:
  demo/build/raw/corpus.jsonl                the demo sample with production Qwen annotations
                                             (select_demo_sample.py; or --annotations PATH)
  demo/build/server/species_cache.json       production species resolution (scripts/build_index.py)
  demo/build/species_overrides.json          manual fixes: {"name as written": "Scientific name" | null}

Output:
  demo/site/data/graph.json                  taxa, features, edges with per-paper evidence
  demo/build/gbif_cache.json                 every GBIF lookup, so rebuilds are offline and reviewable
  demo/build/species_review.tsv              how every species string was resolved (check this!)

Species names are resolved to the GBIF backbone taxonomy:
  1. overrides file
  2. the production species cache, looked up with production's own smart_clean_mention().
     Its keys come from two ID systems: Catalogue of Life IDs (scientific matches from the
     local GBIF v2 matcher, e.g. "8M9J") and GBIF backbone integers (vernacular index and
     GNparser, e.g. "2493633"). Both are mapped onto GBIF backbone keys here.
  3. group words ("bats", "songbirds") -> a higher taxon from GROUPS below
  4. GBIF species/match (scientific names)
  5. GBIF vernacular search, accepting only an exact English common-name match
Unresolved names are listed in species_review.tsv and left out of the graph.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD = ROOT / "demo" / "build"
SITE_DATA = ROOT / "demo" / "site" / "data"
DEFAULT_ANN = BUILD / "raw" / "corpus.jsonl"
PROD_CACHE = BUILD / "server" / "species_cache.json"
CACHE = BUILD / "gbif_cache.json"
OVERRIDES = BUILD / "species_overrides.json"
REVIEW = BUILD / "species_review.tsv"

GBIF = "https://api.gbif.org/v1/"
CLB = "https://api.checklistbank.org/dataset/3LR/"   # latest Catalogue of Life release
BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"
UA = {"User-Agent": "anispeakarchive-demo-builder"}
RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

# Same 13 features as VALID_FEATURES in pipeline_scripts/annotate_qwen.py
FEATURES = [
    "Vocal Auditory Channel", "Turn-taking", "Reference", "Displacement", "Syntax", "Recursion",
    "Semanticity", "Cultural Transmission", "Vocal Learning", "Discreteness",
    "Individual Variation", "Dialect", "Emotion/Affect",
]
# Vocal Auditory Channel applies to almost every paper, so it carries no signal in the graph.
GRAPH_FEATURES = [f for f in FEATURES if f != "Vocal Auditory Channel"]

# Common words that GBIF's vernacular search (and the production vernacular index) resolve
# badly or not at all, e.g. "dolphins" -> mahi-mahi, "fish" -> cod. Checked before the
# production cache. Values are GBIF names; None means "not a taxon, leave it out".
GROUPS = {
    "marine mammal": None, "marine mammals": None, "new world primates": None, "neotropical primates": None,
    "oscine birds": "Passeriformes", "anuran amphibians": "Anura", "orthopterans": "Orthoptera",
    "small rodents": "Rodentia", "midge": "Chironomidae", "midges": "Chironomidae",
    "peacock": "Pavo cristatus", "peafowl": "Pavo cristatus", "starling": "Sturnus vulgaris", "starlings": "Sturnus vulgaris",
    "canary": "Serinus canaria", "canaries": "Serinus canaria", "dog": "Canis lupus familiaris", "dogs": "Canis lupus familiaris",
    "domestic dog": "Canis lupus familiaris", "domestic dogs": "Canis lupus familiaris",
    "marmoset": "Callithrix", "marmosets": "Callithrix", "marmoset monkeys": "Callithrix",
    "squirrel monkey": "Saimiri", "squirrel monkeys": "Saimiri", "green tree frog": "Hylidae",
    "humpback whale": "Megaptera novaeangliae", "humpback whales": "Megaptera novaeangliae",
    "killer whale": "Orcinus orca", "killer whales": "Orcinus orca", "resident killer whales": "Orcinus orca",
    "orca": "Orcinus orca", "orcas": "Orcinus orca", "narwhal": "Monodon monoceros", "narwhals": "Monodon monoceros",
    "bengalese finch": "Lonchura striata", "bengalese finches": "Lonchura striata",
    "ringtailed lemur": "Lemur catta", "ring-tailed lemur": "Lemur catta", "ring-tailed lemurs": "Lemur catta",
    "west african green monkey": "Chlorocebus sabaeus",
    "tephritid fruit fly": "Tephritidae", "acrocephalus warblers": "Acrocephalus@Aves", "ground-dwelling sciurid rodent": "Sciuridae",
    "ground-dwelling sciurid rodents": "Sciuridae", "katydid": "Tettigoniidae", "katydids": "Tettigoniidae",
    "animal": None, "animals": None, "species": None, "mammal": "Mammalia", "mammals": "Mammalia",
    "bird": "Aves", "birds": "Aves", "songbird": "Passeriformes", "songbirds": "Passeriformes",
    "passerine": "Passeriformes", "passerines": "Passeriformes", "oscine": "Passeriformes", "oscines": "Passeriformes",
    "suboscine": "Passeriformes", "suboscines": "Passeriformes", "parrot": "Psittaciformes", "parrots": "Psittaciformes",
    "hummingbird": "Trochilidae", "hummingbirds": "Trochilidae", "seabird": "Aves", "seabirds": "Aves",
    "tit": "Paridae", "tits": "Paridae", "chickadee": "Paridae", "chickadees": "Paridae",
    "bat": "Chiroptera", "bats": "Chiroptera", "microbat": "Chiroptera", "microbats": "Chiroptera",
    "whale": "Cetacea", "whales": "Cetacea", "cetacean": "Cetacea", "cetaceans": "Cetacea",
    # The GBIF backbone has no Mysticeti/Odontoceti/Actinopterygii, so those fall back to Cetacea or are left out.
    "baleen whale": "Cetacea", "baleen whales": "Cetacea", "mysticete": "Cetacea", "mysticetes": "Cetacea",
    "toothed whale": "Cetacea", "toothed whales": "Cetacea", "odontocete": "Cetacea", "odontocetes": "Cetacea",
    "dolphin": "Delphinidae", "dolphins": "Delphinidae", "porpoise": "Phocoenidae", "porpoises": "Phocoenidae",
    "seal": "Phocidae", "seals": "Phocidae", "pinniped": "Pinnipedia", "pinnipeds": "Pinnipedia",
    "elephant": "Elephantidae", "elephants": "Elephantidae",
    "primate": "Primates", "primates": "Primates", "nonhuman primate": "Primates", "nonhuman primates": "Primates",
    "non-human primates": "Primates", "monkey": "Primates", "monkeys": "Primates", "great ape": "Hominidae", "great apes": "Hominidae",
    "ape": "Hominoidea", "apes": "Hominoidea", "rodent": "Rodentia", "rodents": "Rodentia", "mouse": "Mus musculus",
    "mice": "Mus musculus", "rat": "Rattus norvegicus", "rats": "Rattus norvegicus",
    "frog": "Anura", "frogs": "Anura", "toad": "Anura", "toads": "Anura", "anuran": "Anura", "anurans": "Anura",
    "treefrog": "Hylidae", "treefrogs": "Hylidae", "amphibian": "Amphibia", "amphibians": "Amphibia",
    "insect": "Insecta", "insects": "Insecta", "bee": "Anthophila", "bees": "Anthophila", "honeybee": "Apis mellifera",
    "honeybees": "Apis mellifera", "honey bee": "Apis mellifera", "honey bees": "Apis mellifera",
    "cricket": "Gryllidae", "crickets": "Gryllidae", "katydid": "Tettigoniidae", "katydids": "Tettigoniidae",
    "cicada": "Cicadidae", "cicadas": "Cicadidae", "grasshopper": "Acrididae", "grasshoppers": "Acrididae",
    "ant": "Formicidae", "ants": "Formicidae", "moth": "Lepidoptera", "moths": "Lepidoptera",
    "fish": None, "fishes": None, "schooling fish": None, "reptile": "Reptilia", "reptiles": "Reptilia",
    "human": "Homo sapiens", "humans": "Homo sapiens", "people": "Homo sapiens", "infant": "Homo sapiens", "infants": "Homo sapiens",
}


# ---------------- GBIF ----------------

class Gbif:
    def __init__(self, path: pathlib.Path):
        self.path = path
        self.cache: dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.calls = 0

    def get(self, endpoint: str, base: str = GBIF, **q) -> dict:
        key = endpoint + "?" + urllib.parse.urlencode(sorted(q.items()))
        if base != GBIF:
            key = base + key
        if key not in self.cache:
            url = key if base != GBIF else GBIF + key
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                        self.cache[key] = json.load(r)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        self.cache[key] = {}
                        break
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
            self.calls += 1
            time.sleep(0.05)
        return self.cache[key]

    def save(self) -> None:
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False, sort_keys=True, indent=0), encoding="utf-8")

    def match(self, name: str, **hint) -> dict | None:
        m = self.get("species/match", name=name, kingdom="Animalia", strict="false", **hint)
        if m.get("kingdom") != "Animalia" or m.get("confidence", 0) < 90:
            return None
        if m.get("matchType") in ("EXACT", "FUZZY"):
            return m
        # GBIF reports some exact higher-taxon hits (e.g. "Passeriformes") as HIGHERRANK.
        if m.get("matchType") == "HIGHERRANK" and (m.get("canonicalName") or "").lower() == name.lower():
            return m
        return None

    def match_group(self, name: str) -> dict | None:
        """Match a higher taxon by name; ambiguous names (e.g. "Anura") need a rank hint.
        "Name@Class" pins the class, for names shared with plants (e.g. "Acrocephalus@Aves")."""
        if "@" in name:
            name, cls = name.split("@", 1)
            return self.match(name, **{"class": cls})
        m = self.match(name)
        if m:
            return m
        for rank in ("ORDER", "CLASS", "FAMILY", "SUBORDER", "INFRAORDER", "SUPERFAMILY", "GENUS", "SPECIES"):
            m = self.match(name, rank=rank)
            if m and (m.get("canonicalName") or "").lower() == name.lower():
                return m
        return None

    def by_key(self, key: str) -> dict | None:
        """A production-cache usageKey -> GBIF backbone record (accepted usage)."""
        if key.isdigit():                                   # GBIF backbone key
            m = self.get(f"species/{key}")
            if m.get("taxonomicStatus") not in (None, "ACCEPTED", "DOUBTFUL") and m.get("acceptedKey"):
                m = self.get(f"species/{m['acceptedKey']}")
            if not m or m.get("kingdom") != "Animalia":
                return None
            return {**m, "usageKey": m.get("key")}
        t = self.get(f"taxon/{urllib.parse.quote(key)}", base=CLB)   # Catalogue of Life ID
        name = (t.get("name") or {}).get("scientificName") if isinstance(t.get("name"), dict) else None
        return self.match(name) if name else None

    def vernacular(self, name: str) -> dict | None:
        res = self.get("species/search", q=name, qField="VERNACULAR", datasetKey=BACKBONE, limit=20).get("results", [])
        target = name.lower()
        best = None
        for x in res:
            if x.get("kingdom") != "Animalia":
                continue
            names = {v.get("vernacularName", "").lower() for v in x.get("vernacularNames", []) if v.get("language") in ("eng", "en", "", None)}
            if target not in names:
                continue
            rank_ok = x.get("rank") in ("SPECIES", "GENUS", "FAMILY", "ORDER", "CLASS", "SUBORDER", "INFRAORDER", "SUPERFAMILY")
            score = (x.get("taxonomicStatus") == "ACCEPTED", x.get("rank") == "SPECIES", rank_ok, -len(x.get("canonicalName", "")))
            if best is None or score > best[0]:
                best = (score, x)
        if not best:
            return None
        x = best[1]
        # Re-match the canonical name to get the accepted usage and full classification.
        return self.match(x.get("canonicalName") or x.get("scientificName"))


def singular(name: str) -> list[str]:
    out = [name]
    if name.endswith("ies"):
        out.append(name[:-3] + "y")
    if name.endswith("ches") or name.endswith("shes") or name.endswith("xes"):
        out.append(name[:-2])
    if name.endswith("s") and not name.endswith("ss"):
        out.append(name[:-1])
    if name.endswith("mice"):
        out.append(name[:-4] + "mouse")
    return out


NOISE = re.compile(r"^(the|a|an|these|those|both|two|three|several|many|some|other|wild|free-ranging|captive|male|female|"
                   r"adult|juvenile|young|individual|whether|dancing|follower|nestling|nestlings)\s+", re.I)


def clean_name(raw: str) -> str:
    s = re.sub(r"[()\[\]]", " ", raw or "")
    s = re.sub(r"\s+", " ", s).strip(" .,;:")
    prev = None
    while prev != s:
        prev, s = s, NOISE.sub("", s)
    return s


def to_taxon(m: dict) -> dict:
    t = {"key": m.get("acceptedUsageKey") or m.get("usageKey"), "name": m.get("canonicalName") or m.get("scientificName"),
         "rank": (m.get("rank") or "").lower()}
    for r in RANKS:
        t[r] = m.get(r)
    if m.get("synonym") and m.get("species"):
        t["name"] = m["species"]
    if not t["class"] and t["phylum"] == "Chordata" and t["order"]:
        t["class"] = "Actinopterygii"   # the GBIF backbone gives ray-finned fishes no class
    return t


class ProdCache:
    """Production species_cache.json, keyed the way scripts/build_index.py keys it."""

    def __init__(self, path: pathlib.Path):
        self.cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.lower = {}
        for k, v in self.cache.items():
            if isinstance(v, dict) and v.get("usageKey"):
                self.lower.setdefault(k.lower(), v)
        self.clean = None
        if self.cache:
            sys.path.insert(0, str(ROOT / "scripts"))
            sys.path.insert(0, str(ROOT))
            from build_index import smart_clean_mention  # production's own cleaner, so keys line up
            self.clean = smart_clean_mention

    def key_for(self, raw: str) -> str | None:
        if not self.clean:
            return None
        cm = self.clean(raw)
        if not cm:
            return None
        e = self.cache.get(cm)
        if not (isinstance(e, dict) and e.get("usageKey")):
            e = self.lower.get(cm.lower())
        return str(e["usageKey"]) if e and e.get("usageKey") else None


# "field cricket (Teleogryllus oceanicus)", "Schreiber's bat Miniopterus schreibersii"
SCI_IN_NAME = re.compile(r"\(([A-Z][a-z]+(?: [a-z]+){0,2})\)|\b([A-Z][a-z]+ [a-z]{3,}(?: [a-z]{3,})?)$")


def resolve(raw: str, gbif: Gbif, overrides: dict, prod: ProdCache) -> tuple[dict | None, str]:
    name = clean_name(raw)
    low = name.lower()
    if not name:
        return None, "empty"
    if raw in overrides or low in overrides:
        target = overrides.get(raw, overrides.get(low))
        if target is None:
            return None, "override:skip"
        m = gbif.match(target)
        return (to_taxon(m), "override") if m else (None, "override:nomatch")
    if low in GROUPS:
        target = GROUPS[low]
        if target is None:
            return None, "group:skip"
        m = gbif.match_group(target)
        return (to_taxon(m), "group") if m else (None, "group:nomatch")
    # A scientific name written alongside the common name wins over the common name.
    sci = SCI_IN_NAME.search(raw.strip())
    if sci and clean_name(raw) != (sci.group(1) or sci.group(2)):
        m = gbif.match(sci.group(1) or sci.group(2))
        if m and (m.get("rank") or "").upper() not in ("KINGDOM", "PHYLUM"):
            return to_taxon(m), "scientific:in-name"
    key = prod.key_for(raw)
    if key:
        m = gbif.by_key(key)
        if m and (m.get("rank") or "").upper() not in ("KINGDOM", "PHYLUM"):
            return to_taxon(m), "production" + ("" if key.isdigit() else ":col")
    if low in GROUPS:
        target = GROUPS[low]
        if target is None:
            return None, "group:skip"
        m = gbif.match_group(target)
        return (to_taxon(m), "group") if m else (None, "group:nomatch")
    if re.match(r"^[A-Z][a-z]+( [a-z]+){0,2}$", name):          # looks scientific
        m = gbif.match(name)
        if m and (m.get("rank") or "").upper() not in ("KINGDOM", "PHYLUM"):
            return to_taxon(m), "scientific"
    for cand in singular(low):
        if cand in GROUPS and GROUPS[cand]:
            m = gbif.match_group(GROUPS[cand])
            if m:
                return to_taxon(m), "group"
    for cand in singular(low):
        m = gbif.vernacular(cand)
        if m:
            return to_taxon(m), "vernacular"
    return None, "unresolved"


# ---------------- graph ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=pathlib.Path, default=DEFAULT_ANN)
    ap.add_argument("--source", default="production-qwen", help="label stored in graph.json (production-qwen | dev-fixture)")
    args = ap.parse_args()

    papers = {p["id"]: p for p in json.loads((SITE_DATA / "papers.json").read_text(encoding="utf-8"))}
    rows = [json.loads(l) for l in args.annotations.read_text(encoding="utf-8").split("\n") if l.strip()]
    overrides = json.loads(OVERRIDES.read_text(encoding="utf-8")) if OVERRIDES.exists() else {}
    gbif = Gbif(CACHE)
    prod = ProdCache(PROD_CACHE)
    print(f"production species cache: {len(prod.cache):,} entries" if prod.cache else "production species cache: not found, using GBIF only")

    taxa: dict[int, dict] = {}
    edges: dict[tuple[int, str], list] = defaultdict(list)
    paper_taxa: dict[str, list[int]] = defaultdict(list)
    review: list[tuple] = []
    resolved_cache: dict[str, tuple] = {}
    n_used = 0
    try:
        for row in rows:
            pid = re.search(r"(W\d+)", str(row.get("id") or row.get("oa_id") or ""))
            pid = pid.group(1) if pid else None
            if pid not in papers or not row.get("is_relevant", True):
                continue
            feats = [(f.get("feature"), (f.get("evidence") or "").strip()) for f in row.get("features") or [] if isinstance(f, dict)]
            feats = [(f, e) for f, e in feats if f in GRAPH_FEATURES]
            sp_keys: dict[int, str] = {}
            for s in row.get("species") or []:
                if not isinstance(s, dict) or not s.get("name"):
                    continue
                raw = s["name"].strip()
                if raw not in resolved_cache:
                    resolved_cache[raw] = resolve(raw, gbif, overrides, prod)
                    t, how = resolved_cache[raw]
                    review.append((raw, how, t["name"] if t else "", t["rank"] if t else "", t["class"] if t else "", t["order"] if t else ""))
                t, how = resolved_cache[raw]
                if not t or not t["key"]:
                    continue
                taxa.setdefault(t["key"], {**t, "as_written": Counter()})["as_written"][raw.lower()] += 1
                sp_keys.setdefault(t["key"], (s.get("evidence") or raw).strip())
            if not sp_keys:
                continue
            n_used += 1
            paper_taxa[pid] = list(sp_keys)
            for key, sp_ev in sp_keys.items():
                for f, f_ev in feats:
                    # Option 1 (paper-level links): Qwen reports species and features per paper, not per
                    # pair, so every species in a paper is linked to every feature in it. n_taxa lets the
                    # UI tell single-taxon evidence (direct) from multi-taxon papers (co-reported).
                    edges[(key, f)].append({"paper": pid, "n_taxa": len(sp_keys),
                                            "species_evidence": sp_ev[:200], "feature_evidence": f_ev[:300]})
    finally:
        gbif.save()

    # Taxa that appear in at least one edge, plus their paper counts.
    used = {k for k, _ in edges}
    out_taxa = []
    for k in sorted(used, key=lambda k: (taxa[k]["class"] or "", taxa[k]["order"] or "", taxa[k]["name"] or "")):
        t = taxa[k]
        out_taxa.append({
            "key": k, "name": t["name"], "rank": t["rank"],
            **{r: t[r] for r in RANKS[1:]},
            "common": t["as_written"].most_common(1)[0][0],
            "n_papers": sum(1 for v in paper_taxa.values() if k in v),
        })
    out_edges = [{"taxon": k, "feature": f, "n_direct": sum(1 for e in v if e["n_taxa"] == 1),
                  "papers": sorted(v, key=lambda e: (e["n_taxa"] > 1, -papers[e["paper"]]["cited_by"]))}
                 for (k, f), v in sorted(edges.items(), key=lambda kv: (-len(kv[1]), kv[0][1]))]
    feat_counts = Counter()
    for (k, f), v in edges.items():
        feat_counts[f] += len(v)

    graph = {
        "source": args.source,
        "built": date.today().isoformat(),
        "n_papers_annotated": len(rows),
        "n_papers_in_graph": n_used,
        "link_basis": "paper",  # species-feature links are paper-level co-occurrence, not per-pair claims
        "features": [{"name": f, "n_links": feat_counts[f]} for f in GRAPH_FEATURES],
        "taxa": out_taxa,
        "edges": out_edges,
    }
    (SITE_DATA / "graph.json").write_text(json.dumps(graph, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    review.sort(key=lambda r: (r[1] != "unresolved", r[1], r[0].lower()))
    REVIEW.write_text("as_written\tresolved_by\tgbif_name\trank\tclass\torder\n" + "\n".join("\t".join(map(str, r)) for r in review) + "\n", encoding="utf-8")

    multi = sum(1 for v in paper_taxa.values() if len(v) > 1)
    links = [e for v in edges.values() for e in v]
    n_direct = sum(1 for e in links if e["n_taxa"] == 1)
    how = Counter(r[1] for r in review)
    print(f"annotated rows: {len(rows)}  papers in graph: {n_used}  taxa: {len(out_taxa)}  edges: {len(out_edges)}  gbif calls: {gbif.calls}")
    print(f"multi-taxon papers: {multi}/{n_used}  links: {len(links)} ({n_direct} direct, {len(links) - n_direct} co-reported)")
    print(f"species strings: {len(review)}  resolution: {dict(how)}")
    print(f"review: {REVIEW}")


if __name__ == "__main__":
    main()
