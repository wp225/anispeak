#!/usr/bin/env python3
"""Shrink the server's final_relevant.jsonl to the fields the demo needs.

Run this ON THE SERVER. It uses only the standard library and reads one line at a time.

    python3 slim_server_corpus.py data/final_relevant.jsonl data/demo_slim.jsonl.gz

It keeps the OpenAlex fields the demo site shows plus the Qwen annotations, and drops the
heavy or duplicate ones (raw affiliations, ai_metadata, classification, ...). The output
is gzipped JSONL that is safe to copy to a laptop; the demo picks its sample from it locally.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter

ANNOTATION_KEYS = [
    "is_relevant", "species", "stages", "features", "modalities", "contexts", "domains",
    "social_scale", "research_tradition", "paper_type", "has_dataset", "has_code",
    "has_benchmark", "relevance_score", "ai_summary",
]


def slim(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    oa = w.get("open_access") or {}
    topic = w.get("primary_topic") or {}
    out = {
        "id": w.get("id"),
        "doi": w.get("doi"),
        "title": w.get("title") or w.get("display_name"),
        "publication_year": w.get("publication_year"),
        "type": w.get("type"),
        "language": w.get("language"),
        "cited_by_count": w.get("cited_by_count"),
        "abstract_inverted_index": w.get("abstract_inverted_index"),
        "referenced_works": w.get("referenced_works") or [],
        "authorships": [
            {
                "author": {"display_name": (a.get("author") or {}).get("display_name")},
                "institutions": [{"display_name": i.get("display_name")}
                                 for i in a.get("institutions") or [] if isinstance(i, dict)],
            }
            for a in (w.get("authorships") or [])[:30] if isinstance(a, dict)
        ],
        "primary_location": {
            "landing_page_url": loc.get("landing_page_url"),
            "source": {"display_name": src.get("display_name")},
        },
        "open_access": {"is_oa": oa.get("is_oa"), "oa_url": oa.get("oa_url")},
        "primary_topic": {
            "display_name": topic.get("display_name"),
            "subfield": {"display_name": (topic.get("subfield") or {}).get("display_name")},
        },
    }
    for k in ANNOTATION_KEYS:
        if k in w:
            out[k] = w[k]
    return out


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    n = bad = 0
    stats = Counter()
    with open(src, encoding="utf-8") as f, gzip.open(dst, "wt", encoding="utf-8") as g:
        for line in f:
            try:
                w = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            n += 1
            stats["relevant"] += bool(w.get("is_relevant"))
            stats["has_abstract"] += bool(w.get("abstract_inverted_index"))
            stats["has_species"] += bool(w.get("species"))
            stats["has_features"] += bool(w.get("features"))
            stats["species_and_features"] += bool(w.get("species")) and bool(w.get("features"))
            g.write(json.dumps(slim(w), ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"records: {n:,}  unparseable lines: {bad}")
    for k, v in stats.items():
        print(f"  {k:22s} {v:>7,}  ({v / max(1, n):.0%})")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
