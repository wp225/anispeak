# Architecture

## Overview

AniSpeakArchive is organized as a staged NLP and retrieval system. The repository implementation follows a clear pipeline from raw scholarly records to a searchable web application.

```mermaid
flowchart TD
    A[OpenAlex snapshot] --> B[Download stage]
    B --> C[Relevance filtering with SciBERT]
    C --> D[Qwen-based metadata annotation]
    D --> E[Normalized web corpus]
    E --> F[Hybrid index build: BM25 + dense + rerank]
    F --> G[Flask APIs and search UI]
    F --> H[Ask-AI retrieval service]
    D --> I[Species x feature knowledge graph]
    I --> J[Static demo: Explore view]
```

## Components

### 1. Data ingestion

The pipeline entrypoint in [pipeline.py](../pipeline.py) coordinates the stages. The download stage uses [pipeline_scripts/download_snapshot.py](../pipeline_scripts/download_snapshot.py) to pull OpenAlex snapshot partitions into the local data directory.

### 2. Relevance filtering

The BERT filtering stage uses [pipeline_scripts/filter_bert.py](../pipeline_scripts/filter_bert.py) and the training configuration in [configs/bert_classifier.yaml](../configs/bert_classifier.yaml). This stage reduces the full snapshot to papers that are likely relevant to the animal communication domain.

### 3. Annotation and enrichment

The Qwen annotation stage in [pipeline_scripts/annotate_qwen.py](../pipeline_scripts/annotate_qwen.py) enriches retained papers with metadata such as species, stages, features, modalities, and domains.

### 4. Indexing and retrieval

The final corpus is converted into a search-ready format and indexed with hybrid retrieval. The retrieval implementation lives in [anispeakarchive/index/hybrid.py](../anispeakarchive/index/hybrid.py), with dense embeddings in [anispeakarchive/index/dense.py](../anispeakarchive/index/dense.py) and reranking in [anispeakarchive/index/rerank.py](../anispeakarchive/index/rerank.py).

### 5. Application layer

The Flask app in [app.py](../app.py) wires the search service, the Ask-AI service, and the HTTP routes. The app exposes paper search, faceted browsing, auth, bookmarks, citations, and answer generation.

### 6. Knowledge graph

[demo/build/build_species_graph.py](../demo/build/build_species_graph.py) turns the annotations into a graph that links each taxon to the linguistic features reported for it. Each link carries the supporting papers and the evidence quotes. Species names are resolved to GBIF backbone keys with their full lineage, reusing the production species cache. Links are paper-level, and each one is marked as direct or co-reported. Details are in [knowledge-graph.md](knowledge-graph.md).

### 7. Static demo

[demo/](../demo) is a browser-only version of the app for GitHub Pages, built from a sample of about 500 papers from the production corpus. Keyword search runs with MiniSearch, semantic search with `bge-small` through transformers.js, and the two are fused with RRF as in the full app. It also has the knowledge-graph Explore view and pre-written Ask AI examples. A GitHub Actions workflow ([.github/workflows/deploy-demo.yml](../.github/workflows/deploy-demo.yml)) publishes it.

## Design tradeoffs

- The pipeline favors resumability and staged execution over a single monolithic job.
- The retrieval stack combines lexical and dense signals so that exact terminology and semantic similarity both contribute to ranking.
- The project is designed to run on GPU hardware for embeddings and reranking, but the code also contains fallback logic for CPU execution where possible.
- The Ask-AI experience is grounded in retrieved records rather than free-form external knowledge, which is a useful constraint for trustworthy retrieval.
- The knowledge graph links species and features at paper level rather than running a second per-pair extraction. It labels co-reported links instead of correcting them, trading some precision for no extra LLM cost.
