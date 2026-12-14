# AniSpeakArchive static demo

A small version of AniSpeakArchive that runs entirely in the browser, so it can be hosted on GitHub Pages with no server.

| Feature | Full system | Demo |
|---|---|---|
| Corpus | OpenAlex, filtered by a SciBERT classifier and an LLM | A ~500-paper sample of that corpus, chosen to cover each topic and linguistic feature |
| Keyword search | BM25 (LanceDB FTS) | BM25 (MiniSearch, in browser) |
| Semantic search | `bge-m3` on GPU | `bge-small-en-v1.5`: papers embedded at build time, queries embedded in the browser with transformers.js |
| Fusion / rerank | RRF + cross-encoder reranker | RRF, no reranker |
| Facets | LLM annotations (Qwen) | The same Qwen annotations, unchanged |
| Knowledge graph | — | Species × linguistic-feature graph (`data/graph.json`), species resolved to the GBIF taxonomy; Explore heatmap and graph-based answers in Ask AI |
| Claim lineage | — | Stance-tagged claims (supports / refutes / qualifies / inconclusive) per phenomenon × taxon, drawn as timelines linked by citations (`data/lineage.json`) |
| Ask AI | Live, GPU-hosted LLM | 4 pre-written answers (drafted by Claude) that cite only records retrieved from the demo corpus |
| Accounts, bookmarks | Yes | No |

## Layout

```
demo/
  site/                    # what GitHub Pages serves
    index.html, app.js, style.css
    explore.js             # Explore tab: species x feature heatmap over data/graph.json
    graphrag.js            # Ask AI: answers "which animals show X?" from the graph (no LLM)
    lineage.js             # Lineage tab: claim timelines over data/lineage.json
    data/papers.json       # paper records + facets
    data/embeddings.bin    # float32 [n_papers x 384], same order as papers.json
    data/meta.json
    data/ask.json          # Ask AI examples with references
    data/graph.json        # species x linguistic-feature knowledge graph
    data/lineage.json      # stance-tagged claims + citation links between them
  build/
    fetch_openalex.py      # topical OpenAlex sample; used only as the seed for select_demo_sample.py
    slim_server_corpus.py  # 0. run ON THE SERVER: shrink final_relevant.jsonl to the fields the demo needs
    select_demo_sample.py  # 1. pick ~500 papers from the slimmed corpus
    build_site_data.py     # 2. normalise, embed, write site/data/
    build_species_graph.py # 3. resolve species to GBIF, write site/data/graph.json
    build_lineage.py       # 4. resolve claim taxa, add citation links, write site/data/lineage.json
    species_overrides.json # manual species fixes for steps 3 and 4
    gbif_cache.json        # every GBIF/Catalogue of Life lookup, so rebuilds are offline
    species_review.tsv     # how each species name was resolved: check it after a rebuild
    ask_answers.json       # pre-written Ask AI answers (cite [n] from ask_context/)
    ask_context/           # records retrieved for each example question
    server/                # git-ignored: demo_slim.jsonl.gz and species_cache.json from the server
```

## Run locally

```bash
cd demo/site
python -m http.server 8791
# open http://127.0.0.1:8791
```

Open it through a server, not `file://`, because the page fetches its data files.

## Rebuild the data

From the repo root, with the project venv active:

```bash
# On the server (standard library only):
python3 slim_server_corpus.py final_relevant.jsonl demo_slim.jsonl.gz
# Copy demo_slim.jsonl.gz and species_cache.json into demo/build/server/, then locally:
python demo/build/select_demo_sample.py      # writes demo/build/raw/corpus.jsonl (git-ignored)
python demo/build/build_site_data.py
python demo/build/build_species_graph.py

# Claim lineage. On the server (vLLM + GPU), from the repo root:
python3 pipeline_scripts/extract_claims.py --input data/final_relevant.jsonl --output data/claims.jsonl
# Copy claims.jsonl into demo/build/server/, then locally:
python demo/build/build_lineage.py
```

`build_site_data.py` writes the retrieval context for each Ask AI question to `ask_context/`, then merges `ask_answers.json`. Each answer stores the IDs of the records it was written from (`context_ids`). If retrieval now returns different records, the build lists the answer as stale and exits with an error. Rewrite stale answers from `ask_context/*.json`; they may cite only those records.

`build_species_graph.py` resolves species names in this order: `species_overrides.json`, the curated group words in the script (`GROUPS`), a scientific name written in the name itself, the production species cache, then the GBIF API. Group words come before the production cache because the cache maps some common words to the wrong animal (for example "dolphins" to mahi-mahi). Species–feature links are paper-level: every species in a paper is linked to every feature in it. Each link records how many taxa its paper names, so single-taxon ("direct") links can be told apart from co-reported ones.

`extract_claims.py` asks Qwen, for each abstract, which (phenomenon, taxon) claims it makes and whether the paper supports, refutes, qualifies or is inconclusive about each one, with a quote. Quotes are checked against the abstract and claims whose quote isn't found are dropped. It is resumable (re-run the same command after a crash); `--retry-failed` re-runs papers whose output didn't parse, and `--dry-run 3` prints prompts without a GPU. `build_lineage.py` resolves claim taxa with the same resolver as the graph, so lineage threads match Explore cells, and keeps citation links (OpenAlex `referenced_works`) between papers that have claims. In the view, a link between two papers in a thread is labelled "builds on" when their stances match and "disputes" when they are opposite. That label is inferred, not stated by the authors.

## Deploy

1. Push to GitHub.
2. In the repository settings, under **Pages → Build and deployment**, set **Source** to **GitHub Actions**.
3. `.github/workflows/deploy-demo.yml` publishes `demo/site/` on every push to `main` that touches it, or manually from the Actions tab.

The site will be at `https://<your-username>.github.io/<repo-name>/`.
