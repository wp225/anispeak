# Species × linguistic-feature knowledge graph

## Goal

The graph answers one question for comparative animal-communication research: **which language-like features have been reported in which animals, and what is the evidence?**

Keyword search returns the top matches for a query. It cannot reliably answer questions that need every case, such as "which animals show turn-taking?", or comparisons such as "what has been studied in bats compared with cetaceans?". The graph turns the per-paper annotations into a structure that can.

It currently runs inside the static demo (see [demo/README.md](../demo/README.md)), over a 496-paper sample of the production corpus.

## Data model

```
(Taxon) ──EXHIBITS {paper, species evidence, feature evidence}──▶ (Feature)
(Taxon) ──CHILD_OF──▶ genus → family → order → class → phylum   (GBIF backbone)
```

- **Feature nodes:** the 12 linguistic features from the fixed list in [pipeline_scripts/annotate_qwen.py](../pipeline_scripts/annotate_qwen.py): Turn-taking, Reference, Displacement, Syntax, Recursion, Semanticity, Cultural Transmission, Vocal Learning, Discreteness, Individual Variation, Dialect, Emotion/Affect. "Vocal Auditory Channel" is left out because it applies to almost every paper.
- **Taxon nodes:** species names from the annotations, resolved to GBIF backbone keys, with their full lineage.
- **Edges:** each edge links one taxon to one feature and lists every supporting paper. For each paper it keeps the evidence phrase the annotation model quoted for the animal and for the feature.

The output is `demo/site/data/graph.json`:

```json
{
  "source": "production-qwen",
  "link_basis": "paper",
  "n_papers_annotated": 500,
  "n_papers_in_graph": 461,
  "features": [{"name": "Syntax", "n_links": 78}],
  "taxa": [{"key": 2493633, "name": "Taeniopygia guttata", "rank": "species", "class": "Aves", "order": "Passeriformes", "common": "zebra finch", "n_papers": 40}],
  "edges": [{"taxon": 2493633, "feature": "Vocal Learning", "n_direct": 32,
             "papers": [{"paper": "W2135045229", "n_taxa": 1, "species_evidence": "...", "feature_evidence": "..."}]}]
}
```

## How it is built

No new model run is needed. The graph is built from existing outputs of the production pipeline:

| Input | Produced by |
| --- | --- |
| `final_relevant.jsonl`: species, features and evidence per paper | Qwen annotation stage, [pipeline_scripts/annotate_qwen.py](../pipeline_scripts/annotate_qwen.py) |
| `species_cache.json`: species name → taxon ID | Species normalization in [scripts/build_index.py](../scripts/build_index.py) (local GBIF matcher, GNparser, vernacular index) |

The build steps, all in [demo/build/](../demo/build):

1. [slim_server_corpus.py](../demo/build/slim_server_corpus.py) runs on the server and reduces the 880 MB `final_relevant.jsonl` to a 64 MB file that holds only the needed fields.
2. [select_demo_sample.py](../demo/build/select_demo_sample.py) picks about 500 papers. It keeps the demo's original topical sample, then adds the most-cited papers for each feature in turn, rarest feature first, so every feature has evidence.
3. [build_species_graph.py](../demo/build/build_species_graph.py) resolves the species names and writes the graph.

### Species resolution

Each species name the annotation model wrote is resolved in this order:

1. `species_overrides.json`: manual fixes, such as lab mouse strain names.
2. Curated group words (`GROUPS` in the script), such as "bats" → Chiroptera or "dolphins" → Delphinidae.
3. A scientific name written inside the name itself, e.g. "field cricket (*Teleogryllus oceanicus*)".
4. The production species cache, looked up with production's own `smart_clean_mention()` so the keys match.
5. The public GBIF API: scientific-name match, then an exact English common-name match.

All lookups are cached in `gbif_cache.json`, so rebuilds run offline. `species_review.tsv` records how every name was resolved, so it can be checked after a rebuild.

Results for the current sample: 369 distinct species names.

| Resolved by | Names |
| --- | --- |
| Production cache | 222 |
| Curated group words | 84 |
| GBIF scientific match | 22 |
| Scientific name in the name itself | 12 |
| GBIF common-name match | 8 |
| Manual override | 4 |
| Deliberately left out (not a taxon, e.g. "marine mammals") | 7 |
| Unresolved (vague, e.g. "schooling fish") | 10 |

### Direct vs co-reported links

The annotations list species and features per paper, not per species–feature pair. So every species a paper names is linked to every feature it reports. This is a deliberate trade-off: a per-pair extraction pass would need another LLM run.

To keep this honest, each link records how many taxa its paper names:

- A link is **direct** when the paper names one taxon, or when all its taxa fall in the same row of the current view.
- It is **co-reported** when the paper also names other animals, so the feature may belong to one of those instead.

In the current graph, 81% of papers (374 of 461) name a single taxon. Of 1,448 paper-level links, 753 are direct and 695 co-reported.

## Explore view

The demo's Explore tab ([demo/site/explore.js](../demo/site/explore.js)) shows the graph as a taxon × feature heatmap:

- Rows can be grouped by species, genus, family, order or class. Grouping more broadly turns many co-reported links into direct ones.
- Cell colour shows the number of papers. A diagonal hatch marks cells supported only by co-reported links. A "Direct only" toggle counts just direct links.
- Clicking a cell lists the papers, direct ones first, each with the evidence quoted for the animal and for the feature.
- Empty cells are gaps in the sample. They point to combinations that are under-studied, or not studied in this corpus. They do not mean the feature is absent in that animal.

The strongest edges in the current sample:

- zebra finch → Vocal Learning (32 direct papers);
- zebra finch → Individual Variation;
- bottlenose dolphin → Individual Variation;
- honeybee → Displacement (the waggle dance).

Each feature on a paper page also links to its Explore cell, once per animal the paper names.

## Graph-based answers in Ask AI (GraphRAG)

Ask AI's written answers come from the top-10 retrieved papers. That works for "how" and "why" questions, but not for "which animals show X?": the answer can only mention species that happen to appear in those ten papers. [demo/site/graphrag.js](../demo/site/graphrag.js) answers these questions from the graph instead:

1. **Entity linking.** The question is matched against a lexicon of the 12 features (e.g. "combinatorial", "call sequences" → Syntax; "signature whistles" → Individual Variation) and of taxa (common and scientific names from the graph, plus group words such as "bats" → Chiroptera or "birds" → Aves).
2. **Traversal.** With a feature, every taxon linked to it is collected, limited to the named group if there is one. With only an animal, every feature reported for that group is collected.
3. **Ranking.** Taxa with direct evidence come first, then those with the most papers.
4. **Grounding.** Each taxon is shown with the evidence quote and links to its papers. Co-reported links are shown faded with dashed citation markers.

It is deterministic, runs in the browser and uses no LLM. It appears under the written answer for the example questions, and above the retrieved papers for typed questions. Questions that name no feature or animal (e.g. "deep learning for detecting calls") get no graph answer. "Human" is not used as a filter, because "syntax like humans" is a comparison.

For the example question "Which species show evidence of syntax in their calls?", the graph returns **52 taxa across 54 papers**, 32 of them with direct evidence. The 9 papers the written answer cites cover **11** of those taxa. This is the gap the graph closes. Note that the comparison counts taxa, not correctness: some graph links come from annotation errors or are co-reported.

## Findings about the production species data

Building the graph exposed two issues in the production species normalization. They affect species facets and counts in the full app, not only the graph.

1. **Two ID systems in one cache.** Scientific-name matches from the local GBIF v2 matcher store Catalogue of Life IDs (e.g. `8M9J`). Vernacular-index and GNparser matches store GBIF backbone integers (e.g. `2493633`). The same species can therefore get two different IDs, depending on whether a paper used its common or scientific name. The graph build maps both onto GBIF backbone keys.
2. **Wrong common-name matches for generic words.** The vernacular index resolves some common words to an unrelated species:

   | Name in paper | Resolved to |
   | --- | --- |
   | dolphins | *Coryphaena hippurus* (mahi-mahi, a fish) |
   | fish | *Gadus morhua* (cod) |
   | toads | *Sphoeroides maculatus* (a pufferfish) |
   | peacock | *Aglais io* (peacock butterfly) |

   Separately, names like "field cricket (*Teleogryllus oceanicus*)" lose the scientific name in the parentheses during cleaning and resolve to a different species. The graph build avoids both problems by checking curated group words and in-name scientific names before the cache.

## Limitations

- **Sample, not full corpus.** The graph covers the 496-paper demo sample. The build scripts take any `final_relevant.jsonl`, but the full corpus has not been graphed.
- **Annotation errors carry through.** Features and species come from the LLM annotations unchanged. The evidence quotes make errors visible: for example, one mobbing-call paper is tagged Individual Variation with evidence that is really about meaning.
- **Paper-level links** can attach a feature to the wrong species in papers that name several animals. They are labelled as co-reported, but not corrected.
- **Taxonomy gaps.** The GBIF backbone has no *Actinopterygii*, *Mysticeti* or *Odontoceti* nodes. Ray-finned fishes are labelled Actinopterygii by the build, and baleen and toothed whales fall back to Cetacea.
- **No evaluation yet.** Species resolution was reviewed by hand on this sample. There is no labelled benchmark for resolution accuracy or link correctness.

## Next steps

- **Combine graph and text in the full app:** pass the graph's taxon list and evidence to the LLM as context, so written answers to "which animals" questions become complete too, and evaluate entity linking on real user questions.
- **Per-pair extraction** for multi-species papers, if co-reported links turn out to mislead.
- **Fix the production species cache:** one ID system, and group words resolved before the vernacular index.
- **Link prediction** on the full-corpus graph, to suggest species–feature combinations likely to be studied next.
