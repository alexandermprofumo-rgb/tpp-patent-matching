# Patent and Literature Matching for Global Health Target Product Profiles

Alex Profumo · December 2026

WHO, UNICEF, FIND and other organizations publish target product profiles (TPPs) specifying the requirements for medical technologies in resource-limited settings. I developed a pipeline that searches expired patents and scientific literature for existing technologies that could meet these requirements directly or through modification.

The pipeline evaluates candidates against individual product requirements, supports its assessments with quotations from the source documents, and uses several stages of language model screening to evaluate large numbers of candidates at low cost.

This repository contains the pipeline implementation, including TPP parsing, corpus construction, retrieval, screening, modification analysis, expert-review document generation, model prompts and evaluation rubrics. A synthetic corpus is provided for testing without API access.

Developed March–July 2026.

## Results from the full screening run (v3.4, June 2026)

Aggregate results only.

| Metric | Result |
|---|---|
| Patent corpus | 22,522 patents (12,434 CN, 6,012 US, 1,050 JP, 458 EP, others) |
| Publication corpus | 15,855 publications |
| Product needs | 163 |
| Candidate pairs after retrieval | 80,665 |
| Tier 1 screening (Haiku) | 6,811 passed (8.4%) |
| Tier 2 claims analysis (Sonnet) | 328 strong, 1,141 partial, 3,383 no match |
| Constraint check | 182 clear, 11 flagged |
| Synthesis | 35 strong, 43 partial, 115 weak |
| Modification analyses (Opus) | 26 |
| Needs with at least one strong or partial candidate | 15 of 163 |
| Logged cost, Tiers 1–2 | Approximately $52 across 4,791 batched requests ($0.0006 per initial candidate pair; see Known limitations) |

Most unmatched needs were evaluated using a general patent corpus rather than a targeted search. These results therefore cannot establish that suitable technologies do not exist.

## Pipeline architecture

Lower-cost models perform initial screening, reserving more expensive models for detailed analysis of promising candidates.

| Stage | Model | Function |
|---|---|---|
| Retrieval (`step3_hybrid`) | None | FAISS (all-mpnet-base-v2) and BM25 combined with weights of 0.7 and 0.3, patent family deduplication and per-need retrieval thresholds. |
| Tier 1 (`step4_tier1_screen`) | Haiku | Determines whether the candidate addresses the need, with a supporting quotation. |
| Tier 2 (`step5_claims_analysis`) | Sonnet | Evaluates claims and methods against each requirement, assigning strong, partial or no match classifications. |
| Constraint check (`step6_constraint_check`) | Haiku | Identifies disqualifying constraints, such as unavailable infrastructure or intellectual property restrictions. |
| Synthesis (`step7_synthesis`) | Haiku | Assesses the overall applicability of the candidate to the need. |
| Pre-modification screen | Sonnet | Determines whether the candidate warrants detailed modification analysis. |
| Modification pathways (`step8_modification`) | Opus | Proposes adaptations to expired patents, supported by relevant PubMed literature. |
| Multi-source combination (`step8_multi_source`) | Sonnet, then Opus | Evaluates whether multiple partial matches could collectively satisfy the requirements. |
| Expert review (`step8b_expert_review`) | Opus | Generates an assessment document for review by a domain expert. |

Publications undergo evaluation through the synthesis stage and serve as supporting evidence and inputs to multi-source combinations. Modification analysis is restricted to patents. All generated documents are identified as AI-generated material for expert evaluation.

`step10_runner.py` orchestrates the pipeline with checkpoints and version-specific caching. `batch_pipeline.py` executes the same stages using the Anthropic Message Batches API at reduced cost.

## Running the demo (no API key required)

Python 3.11 or newer.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python demo/build_synthetic_corpus.py      # 3 invented needs, 40 patents, 10 papers
python step10_runner.py --dry-run          # the whole funnel with mock model responses
python test_step8_gate.py                  # the multi-source combination gate
```

The first run downloads the embedding model (approximately 420 MB). Results are saved to `outputs/`. Dry-run mode uses predefined model responses to test retrieval, caching, stage logic and output generation without live API calls.

## Running the full pipeline

Live execution requires `ANTHROPIC_API_KEY`. Corpus construction also uses `LENS_API_TOKEN` (Lens.org), `USPTO_API_KEY`, `NCBI_API_KEY` (PubMed) and `OPENALEX_MAILTO` (OpenAlex). All credentials and configuration values are read from environment variables.

1. Parse product profiles into needs: `extract_find_tpps.py`, `extract_new_who_tpps.py`, `extract_unicef_tpps.py`, then `split_needs.py`. The profiles are public; download them from the [WHO target product profiles](https://www.who.int/observatories/global-observatory-on-health-research-and-development/analyses-and-syntheses/target-product-profile/who-target-product-profiles), [UNICEF](https://www.unicef.org/supply/target-product-profiles) and [FIND](https://www.finddx.org/).
2. Build the corpus: `lens_corpus_builder.py`, `corpus_expander_v3.py`, `openalex_corpus_builder.py`, `publication_corpus_builder.py`, `deduplicate_patent_families.py`.
3. Build the indexes: `step1_rebuild_faiss.py`, `step2_rebuild_pub_faiss.py`.
4. Run: `python step10_runner.py` (add `--batch` for the Batches API, `--needs ID ...` to limit the run, `--cost-report` to read the cost log).

`patents_scraper.py` retrieves patent claims from Google Patents. Review the site's terms of use before running automated queries.

## Known limitations

- Claims extraction primarily supports US patents. Many CN, JP and EP patents are evaluated using abstracts alone because their claims cannot be retrieved through the current method.
- Batch cost estimates use Sonnet pricing for all requests, regardless of the model used. Reported batch costs are therefore approximate.
- `step8_evidence_resolution.py` and `step8b_v2.py` (a deterministic expert-review renderer) have not yet been integrated into the pipeline runner.
- Tier 1 randomizes candidate order before batching, so candidate order may differ between runs.

## Materials not included

- Patent and publication corpora, subject to Lens and publisher redistribution restrictions.
- Vector indexes and parsed product profiles containing verbatim source text.
- Identified matches, near-matches and expert-review documents.
- Correspondence with experts.
- Run logs, manually refined search plans and scripts developed for individual matches.

## Authorship

I designed and directed this project; implementation used AI coding tools under my direction.

## License

Code: MIT (`LICENSE`). Documentation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
