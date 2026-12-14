#!/usr/bin/env python3
"""Build demo/site/data/lineage.json: stance-tagged claims linked by citations.

Input is the output of pipeline_scripts/extract_claims.py (run on the server with Qwen):
one line per paper with claims like
    {"phenomenon": "Vocal Learning", "taxon": "chimpanzees", "stance": "refutes", ...}

This script
  1. keeps claims from papers that are in the demo site (papers.json),
  2. resolves each claim's taxon to a GBIF backbone key with the same resolver as the
     knowledge graph (build_species_graph.resolve), so threads line up with Explore,
  3. adds the citation links between those papers from OpenAlex referenced_works.

The site groups claims into threads (phenomenon x taxon, at the rank the reader picks)
and draws each thread as a timeline. Citation edges inside a thread are labelled
"builds on" (same stance) or "disputes" (opposite stance); that label is inferred from
stance + citation, the abstract rarely names the paper it disputes.

    python3 demo/build/build_lineage.py --claims demo/build/server/claims.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from datetime import date

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_species_graph import (  # noqa: E402  (same resolver as the knowledge graph)
    CACHE, OVERRIDES, PROD_CACHE, RANKS, SITE_DATA, BUILD, Gbif, ProdCache, resolve,
)

DEFAULT_CLAIMS = BUILD / "server" / "claims.jsonl"
CORPUS = BUILD / "raw" / "corpus.jsonl"
HOMO_SAPIENS = 2436436
STANCES = ["supports", "qualifies", "inconclusive", "refutes"]


def wid(s) -> str | None:
    m = re.search(r"(W\d+)", str(s or ""))
    return m.group(1) if m else None


def read_claims(path: pathlib.Path) -> dict[str, dict]:
    """Last line per paper wins (extract_claims.py --retry-failed appends newer lines)."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("id"):
            out[r["id"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", type=pathlib.Path, default=DEFAULT_CLAIMS)
    ap.add_argument("--corpus", type=pathlib.Path, default=CORPUS, help="JSONL with referenced_works")
    ap.add_argument("--source", default="production-qwen", help="label stored in lineage.json (production-qwen | dev-fixture)")
    args = ap.parse_args()

    papers = {p["id"]: p for p in json.loads((SITE_DATA / "papers.json").read_text(encoding="utf-8"))}
    recs = read_claims(args.claims)
    status = Counter(r.get("status") for r in recs.values())
    models = Counter(r.get("model") for r in recs.values() if r.get("model"))

    refs: dict[str, list[str]] = {}
    for line in args.corpus.read_text(encoding="utf-8").splitlines():
        if line.strip():
            w = json.loads(line)
            i = wid(w.get("id"))
            if i:
                refs[i] = [r for r in (wid(x) for x in w.get("referenced_works") or []) if r]

    overrides = json.loads(OVERRIDES.read_text(encoding="utf-8")) if OVERRIDES.exists() else {}
    gbif = Gbif(CACHE)
    prod = ProdCache(PROD_CACHE)
    resolved: dict[str, tuple] = {}
    taxa: dict[int, dict] = {}
    written: dict[int, Counter] = {}
    claims: list[dict] = []
    skipped = Counter()
    try:
        for pid, r in recs.items():
            if pid not in papers:
                skipped["paper not in site"] += len(r.get("claims") or [])
                continue
            for c in r.get("claims") or []:
                raw = (c.get("taxon") or "").strip()
                if raw not in resolved:
                    resolved[raw] = resolve(raw, gbif, overrides, prod)
                t, how = resolved[raw]
                if not t or not t.get("key"):
                    skipped["taxon unresolved"] += 1
                    continue
                if t["key"] == HOMO_SAPIENS:
                    skipped["human"] += 1
                    continue
                taxa.setdefault(t["key"], t)
                written.setdefault(t["key"], Counter())[raw.lower()] += 1
                claims.append({
                    "p": pid, "y": papers[pid].get("year"), "f": c["phenomenon"], "t": t["key"],
                    "s": c["stance"], "b": c.get("basis", "own_evidence"),
                    "c": c.get("claim", ""), "q": c.get("quote", ""), "w": raw,
                })
    finally:
        gbif.save()

    with_claims = {c["p"] for c in claims}
    cites = {p: sorted(set(r) & with_claims - {p}) for p, r in refs.items() if p in with_claims}
    cites = {p: v for p, v in cites.items() if v}

    out = {
        "source": args.source,
        "model": models.most_common(1)[0][0] if models else None,
        "built": date.today().isoformat(),
        "n_papers_processed": len(recs),
        "n_papers_with_claims": len(with_claims),
        "stances": STANCES,
        "taxa": [{"key": k, "name": t["name"], "rank": t["rank"], **{r: t[r] for r in RANKS[1:]},
                  "common": written[k].most_common(1)[0][0]} for k, t in sorted(taxa.items())],
        "claims": sorted(claims, key=lambda c: (c["f"], c["t"], c["y"] or 0, c["p"])),
        "cites": cites,
    }
    (SITE_DATA / "lineage.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    threads = Counter((c["f"], c["t"]) for c in claims)
    stance_by_thread: dict[tuple, set] = {}
    for c in claims:
        stance_by_thread.setdefault((c["f"], c["t"]), set()).add(c["s"])
    contested = [k for k, s in stance_by_thread.items() if "supports" in s and ("refutes" in s or "qualifies" in s)]
    n_edges = sum(len(v) for v in cites.values())
    print(f"papers processed: {len(recs):,}  status: {dict(status)}")
    print(f"claims in site: {len(claims):,} from {len(with_claims):,} papers  stances: {dict(Counter(c['s'] for c in claims))}")
    print(f"skipped: {dict(skipped)}  taxa: {len(taxa)}  threads: {len(threads)} ({sum(1 for v in threads.values() if v > 1)} with 2+ papers)")
    print(f"contested threads (species level): {len(contested)}  citation links between claim papers: {n_edges}")
    print(f"wrote {SITE_DATA / 'lineage.json'}")


if __name__ == "__main__":
    main()
