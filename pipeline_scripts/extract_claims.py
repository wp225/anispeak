#!/usr/bin/env python3
"""
extract_claims.py — stance-aware claim extraction for the lineage view
======================================================================

For every paper, ask Qwen which (linguistic phenomenon, animal taxon) claims the abstract
makes and what the paper's STANCE is on each one:

    supports      the paper presents evidence or argues that the taxon has the phenomenon
    refutes       evidence against it, failure to find it, or an earlier claim shown wrong
    qualifies     present only in a limited / conditional / reinterpreted form
    inconclusive  tested, but results ambiguous or mixed

The demo's lineage view groups claims into threads (phenomenon x taxon) and draws them on a
timeline, linked by citations, so you can see "X in species Y" being claimed, disputed and
re-claimed over the years.

Run ON THE SERVER (needs vLLM + GPU). Input can be final_relevant.jsonl, the slimmed
demo_slim.jsonl.gz, or any OpenAlex-style JSONL (.gz ok).

    # check prompts without a GPU
    python3 extract_claims.py --input data/final_relevant.jsonl --dry-run 3

    # demo sample only (ids taken from a JSONL or a plain list of W-ids)
    python3 extract_claims.py --input data/final_relevant.jsonl --ids demo_ids.txt \
        --output data/claims.jsonl

    # full corpus (resumable: re-run the same command after a crash)
    python3 extract_claims.py --input data/final_relevant.jsonl --output data/claims.jsonl

Output: one JSON line per paper
    {"id": "W...", "year": 2004, "status": "ok|no_claims|parse_fail|no_abstract",
     "claims": [{"phenomenon", "taxon", "stance", "basis", "claim", "quote"}],
     "n_dropped": 0, "model": "..."}
Later lines for the same id override earlier ones (used by --retry-failed).
Quotes are checked against the title + abstract; claims whose quote is not found are dropped
and counted in n_dropped, so hallucinated evidence never reaches the site.
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import json
import os
import re
import sys
import time
from datetime import datetime

DEFAULT_MODEL = "/supernova/data/model_checkpoints/Qwen2.5-14B-Instruct"
BATCH_SIZE = 256
MIN_ABSTRACT_CHARS = 200
MAX_CLAIMS = 6

PHENOMENA = [
    "Turn-taking", "Reference", "Displacement", "Syntax", "Recursion", "Semanticity",
    "Cultural Transmission", "Vocal Learning", "Discreteness", "Individual Variation",
    "Dialect", "Emotion/Affect",
]
_PHEN_LC = {p.lower(): p for p in PHENOMENA}
_PHEN_LC.update({"emotion": "Emotion/Affect", "affect": "Emotion/Affect", "emotion / affect": "Emotion/Affect",
                 "turn taking": "Turn-taking", "referentiality": "Reference", "dialects": "Dialect"})
STANCES = {"supports", "refutes", "qualifies", "inconclusive"}
BASES = {"own_evidence", "synthesis", "background"}
HUMAN = re.compile(r"\b(human|humans|homo sapiens|people|infants?|children|adults?|participants|listeners)\b", re.I)

SYSTEM = """You extract scientific CLAIMS about animal communication from a paper's title and abstract.

A claim links ONE linguistic phenomenon to ONE animal taxon and records the paper's STANCE on whether that taxon has the phenomenon.

PHENOMENA (use these exact names, nothing else):
- Turn-taking: alternating / antiphonal / duet exchanges timed to each other
- Reference: calls that designate external objects, predators, food or events
- Displacement: communicating about things not present in time or space
- Syntax: ordered combination of units where order or combination matters
- Recursion: hierarchical embedding of structures within structures
- Semanticity: signals with stable meanings (meaning, not just context)
- Cultural Transmission: signals passed on socially / across generations
- Vocal Learning: producing new or modified vocalizations by imitation or learning
- Discreteness: signals made of distinct, categorical units
- Individual Variation: signals that carry individual identity or signature
- Dialect: population- or group-specific signal variants
- Emotion/Affect: signals that encode emotional or arousal state

STANCE (what THIS paper concludes for THIS taxon):
- supports: presents evidence or argues that the taxon HAS the phenomenon
- refutes: evidence that the taxon does NOT have it, failure to find it, or argues an earlier claim of it is wrong or better explained by a simpler mechanism
- qualifies: present only in a limited, conditional or weaker form, or reinterpreted (e.g. "functionally referential but not semantic", "combinations but not compositional")
- inconclusive: tested for it, but the results are ambiguous or mixed

BASIS:
- own_evidence: from this paper's own data, experiments or analysis
- synthesis: this paper is a review, meta-analysis or theoretical argument
- background: the abstract only reports what OTHER studies found

RULES:
1. Only make a claim when the abstract says something about WHETHER the taxon has the phenomenon. Merely recording, classifying or detecting calls is not a claim, unless the result itself shows the phenomenon (e.g. calls reliably identify individuals -> Individual Variation, supports).
2. One claim per (phenomenon, taxon) pair. At most 6 claims. Prefer the most specific taxon named.
3. Do not make claims about humans, or about "animals" in general.
4. taxon: the animal exactly as written in the text (e.g. "chimpanzees", "Parus minor").
5. quote: copy a fragment VERBATIM from the title or abstract (max 40 words) that shows the stance. Do not paraphrase the quote.
6. claim: one plain sentence (max 25 words) stating the claim for that taxon, so the stance is clear without the quote.
7. If there are no claims, return {"claims": []}.

Return ONLY JSON:
{"claims": [{"phenomenon": "...", "taxon": "...", "stance": "...", "basis": "...", "claim": "...", "quote": "..."}]}

EXAMPLE
TITLE: Do wren duets reflect coordination? A playback test
ABSTRACT: Earlier work proposed that plain wrens coordinate their duets. Using playback we found that partners did not adjust their phrase timing to each other; apparent alternation arose from fixed song rhythms. Calls did, however, differ consistently between individuals.
OUTPUT:
{"claims": [{"phenomenon": "Turn-taking", "taxon": "plain wrens", "stance": "refutes", "basis": "own_evidence", "claim": "Plain wren partners do not coordinate phrase timing; apparent alternation comes from fixed song rhythms.", "quote": "partners did not adjust their phrase timing to each other"}, {"phenomenon": "Individual Variation", "taxon": "plain wrens", "stance": "supports", "basis": "own_evidence", "claim": "Plain wren calls differ consistently between individuals.", "quote": "Calls did, however, differ consistently between individuals"}]}"""


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def open_any(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def wid(p: dict) -> str | None:
    m = re.search(r"(W\d+)", str(p.get("id") or p.get("oa_id") or ""))
    return m.group(1) if m else None


def abstract_of(p: dict) -> str:
    if isinstance(p.get("abstract"), str) and p["abstract"].strip():
        return p["abstract"].strip()
    inv = p.get("abstract_inverted_index")
    if not isinstance(inv, dict) or not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


def species_hint(p: dict) -> str:
    names = []
    for s in p.get("species") or []:
        n = s.get("name") if isinstance(s, dict) else s
        if isinstance(n, str) and n.strip() and n.strip().lower() not in {x.lower() for x in names}:
            names.append(n.strip())
    return ", ".join(names[:12])


def user_message(p: dict) -> str:
    hint = species_hint(p)
    return (f"TITLE: {(p.get('title') or p.get('display_name') or '').strip()}\n"
            f"YEAR: {p.get('publication_year') or ''}\n\n"
            f"ABSTRACT: {abstract_of(p)}\n\n"
            + (f"ANIMALS MENTIONED (from an earlier pass, may be incomplete): {hint}\n" if hint else ""))


def chatml(p: dict) -> str:
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_message(p)}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def extract_json(text: str):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    for cand in (text.strip(), m.group() if m else None):
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


_NORM = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‐": "-", " ": " "})


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", s.translate(_NORM).lower())).strip()


def quote_found(quote: str, source_norm: str) -> bool:
    q = norm(quote)
    if len(q) < 8:
        return False
    if q in source_norm:
        return True
    # Tolerate small copy errors (dropped word, changed punctuation): the longest matching
    # block must cover 85% of the quote.
    m = difflib.SequenceMatcher(None, source_norm, q, autojunk=False)
    blocks = m.get_matching_blocks()
    covered = sum(b.size for b in blocks)
    return covered / len(q) >= 0.85 and max(b.size for b in blocks) >= min(len(q), 25)


def validate(raw, p: dict) -> tuple[list[dict], int]:
    items = raw.get("claims") if isinstance(raw, dict) else raw if isinstance(raw, list) else None
    if not isinstance(items, list):
        raise ValueError("no claims list")
    source = norm(f"{p.get('title') or ''} {abstract_of(p)}")
    out, seen, dropped = [], set(), 0
    for c in items:
        if not isinstance(c, dict):
            dropped += 1
            continue
        phen = _PHEN_LC.get(str(c.get("phenomenon") or "").strip().lower())
        taxon = str(c.get("taxon") or "").strip()
        stance = str(c.get("stance") or "").strip().lower()
        basis = str(c.get("basis") or "own_evidence").strip().lower().replace(" ", "_")
        quote = str(c.get("quote") or "").strip().strip('"')
        claim = str(c.get("claim") or "").strip()
        if (not phen or not taxon or stance not in STANCES or HUMAN.fullmatch(taxon.lower())
                or taxon.lower() in {"animals", "animal", "species", "nonhuman animals", "non-human animals"}):
            dropped += 1
            continue
        if not quote_found(quote, source):
            dropped += 1
            continue
        key = (phen, taxon.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({"phenomenon": phen, "taxon": taxon[:120], "stance": stance,
                    "basis": basis if basis in BASES else "own_evidence",
                    "claim": claim[:300], "quote": quote[:400]})
        if len(out) >= MAX_CLAIMS:
            break
    return out, dropped


def load_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    ids = set()
    with open_any(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    i = wid(json.loads(line))
                except Exception:
                    i = None
            else:
                m = re.search(r"(W\d+)", line)
                i = m.group(1) if m else None
            if i:
                ids.add(i)
    return ids


def load_done(path: str, retry_failed: bool) -> set[str]:
    done: dict[str, str] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["id"]] = r.get("status", "")
                except Exception:
                    continue
    return {i for i, s in done.items() if not (retry_failed and s == "parse_fail")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="final_relevant.jsonl / demo_slim.jsonl.gz / corpus.jsonl")
    ap.add_argument("--output", default="claims.jsonl")
    ap.add_argument("--ids", help="only these papers: JSONL with an id field, or one W-id per line")
    ap.add_argument("--limit", type=int, default=0, help="stop after N papers (testing)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--retry-failed", action="store_true", help="re-run papers whose output was parse_fail")
    ap.add_argument("--dry-run", type=int, default=0, metavar="N", help="print N prompts and exit (no GPU)")
    args = ap.parse_args()

    only = load_ids(args.ids)
    done = set() if args.dry_run else load_done(args.output, args.retry_failed)
    log(f"input={args.input}  output={args.output}  only={len(only) if only else 'all'}  already done={len(done):,}")

    def papers():
        n = 0
        with open_any(args.input) as f:
            for line in f:
                try:
                    p = json.loads(line)
                except Exception:
                    continue
                i = wid(p)
                if not i or i in done or (only is not None and i not in only):
                    continue
                if p.get("is_relevant") is False or p.get("is_relevant") == 0:
                    continue
                p["_id"] = i
                yield p
                n += 1
                if args.limit and n >= args.limit:
                    return

    if args.dry_run:
        for k, p in enumerate(papers()):
            if k >= args.dry_run:
                break
            print("=" * 80)
            print(chatml(p))
        return

    from vllm import LLM, SamplingParams
    try:
        import torch
        n_gpu = max(1, torch.cuda.device_count())
    except Exception:
        n_gpu = 1
    log(f"loading {args.model} on {n_gpu} GPU(s)")
    llm = LLM(model=args.model, tensor_parallel_size=n_gpu, gpu_memory_utilization=args.gpu_mem_util,
              trust_remote_code=True, max_model_len=8192, dtype="bfloat16")
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=900,
                            stop=["<|im_end|>", "<|endoftext|>"])

    def prompt(p: dict) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(p)}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return chatml(p)

    stats = {"ok": 0, "no_claims": 0, "parse_fail": 0, "no_abstract": 0, "claims": 0, "dropped": 0}
    stance_n: dict[str, int] = {}
    t0 = time.time()
    with open(args.output, "a", encoding="utf-8") as out:
        def write(rec: dict) -> None:
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

        batch: list[dict] = []

        def flush() -> None:
            if not batch:
                return
            results = llm.generate([prompt(p) for p in batch], params, use_tqdm=False)
            for p, r in zip(batch, results):
                text = r.outputs[0].text if r.outputs else ""
                rec = {"id": p["_id"], "year": p.get("publication_year"), "model": os.path.basename(args.model.rstrip("/"))}
                try:
                    claims, dropped = validate(extract_json(text), p)
                    rec.update(status="ok" if claims else "no_claims", claims=claims, n_dropped=dropped)
                    stats["ok" if claims else "no_claims"] += 1
                    stats["claims"] += len(claims)
                    stats["dropped"] += dropped
                    for c in claims:
                        stance_n[c["stance"]] = stance_n.get(c["stance"], 0) + 1
                except Exception as e:
                    rec.update(status="parse_fail", claims=[], error=str(e)[:200], raw=text[:500])
                    stats["parse_fail"] += 1
                write(rec)
            out.flush()  # every batch: a crash loses at most one batch
            n = sum(stats[k] for k in ("ok", "no_claims", "parse_fail", "no_abstract"))
            log(f"{n:,} papers  {stats}  stances={stance_n}  {n / max(1e-9, time.time() - t0):.1f} papers/s")
            batch.clear()

        for p in papers():
            if len(abstract_of(p)) < MIN_ABSTRACT_CHARS:
                write({"id": p["_id"], "year": p.get("publication_year"), "status": "no_abstract", "claims": []})
                stats["no_abstract"] += 1
                continue
            batch.append(p)
            if len(batch) >= args.batch:
                flush()
        flush()

    log(f"done. {stats}  stances={stance_n}")
    if stats["parse_fail"]:
        log(f"{stats['parse_fail']} parse failures: re-run with --retry-failed")


if __name__ == "__main__":
    sys.exit(main())
