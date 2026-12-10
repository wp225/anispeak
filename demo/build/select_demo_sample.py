"""Pick the demo's papers from the production corpus (the Qwen-annotated final_relevant.jsonl).

Input:
  demo/build/server/demo_slim.jsonl.gz   final_relevant.jsonl slimmed on the server by slim_server_corpus.py
  demo/build/raw/openalex.jsonl          the original topical OpenAlex sample (fetch_openalex.py), used as the seed

Output:
  demo/build/raw/corpus.jsonl            the selected records: OpenAlex fields plus Qwen annotations

Selection:
  1. Every seed paper that is also in the production corpus. These keep the demo's topical
     spread (whales, birdsong, bats, ...) and most of the example search results.
  2. Top-up to TARGET papers, round-robin over the linguistic features (rarest first): each round
     adds the most-cited unpicked paper that reports that feature and names at least one species.
     This makes sure every feature in the knowledge graph has evidence behind it.
Only papers with a usable abstract are eligible.
"""
from __future__ import annotations

import gzip
import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from corpus.schema import _abstract_from_inverted_index  # noqa: E402

BUILD = ROOT / "demo" / "build"
SLIM = BUILD / "server" / "demo_slim.jsonl.gz"
SEED = BUILD / "raw" / "openalex.jsonl"
OUT = BUILD / "raw" / "corpus.jsonl"

TARGET = 500
MIN_ABSTRACT_CHARS = 200
FEATURES = [
    "Turn-taking", "Reference", "Displacement", "Syntax", "Recursion", "Semanticity",
    "Cultural Transmission", "Vocal Learning", "Discreteness", "Individual Variation",
    "Dialect", "Emotion/Affect",
]


def wid(w: dict) -> str:
    return (w.get("id") or "").rsplit("/", 1)[-1]


def features_of(w: dict) -> set[str]:
    return {f.get("feature") for f in w.get("features") or []
            if isinstance(f, dict) and not f.get("out_of_schema")} & set(FEATURES)


def main() -> None:
    seed = {wid(json.loads(l)) for l in SEED.read_text(encoding="utf-8").split("\n") if l.strip()}

    pool: dict[str, dict] = {}
    with gzip.open(SLIM, "rt", encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            if not w.get("is_relevant") or not (w.get("title") or "").strip():
                continue
            if len(_abstract_from_inverted_index(w.get("abstract_inverted_index")) or "") < MIN_ABSTRACT_CHARS:
                continue
            pool[wid(w)] = w
    print(f"eligible papers in production corpus: {len(pool):,}")

    picked = [i for i in sorted(seed) if i in pool]
    print(f"seed papers kept: {len(picked)} of {len(seed)}")
    chosen = set(picked)

    # Candidates per feature, most cited first.
    by_feat = {f: [] for f in FEATURES}
    for i, w in pool.items():
        if not w.get("species"):
            continue
        for f in features_of(w):
            by_feat[f].append(i)
    for f in by_feat:
        by_feat[f].sort(key=lambda i: -(pool[i].get("cited_by_count") or 0))

    have = Counter(f for i in chosen for f in features_of(pool[i]))
    order = sorted(FEATURES, key=lambda f: len(by_feat[f]))   # rarest first
    cursors = {f: 0 for f in FEATURES}
    while len(picked) < TARGET and any(cursors[f] < len(by_feat[f]) for f in order):
        for f in order:
            if len(picked) >= TARGET:
                break
            lst = by_feat[f]
            while cursors[f] < len(lst) and lst[cursors[f]] in chosen:
                cursors[f] += 1
            if cursors[f] < len(lst):
                i = lst[cursors[f]]
                picked.append(i)
                chosen.add(i)
                have.update(features_of(pool[i]))

    OUT.write_text("".join(json.dumps(pool[i], ensure_ascii=False, separators=(",", ":")) + "\n" for i in picked),
                   encoding="utf-8")
    print(f"selected: {len(picked)} -> {OUT}")
    for f in FEATURES:
        print(f"  {f:22s} papers in sample: {have[f]:>4}   in corpus: {len(by_feat[f]):>6,}")


if __name__ == "__main__":
    main()
