"""File paths, model names, retrieval weights and thresholds shared by every step of the
pipeline.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)
EXPERT_REVIEW_DIR = OUTPUTS_DIR / "expert_review"
EXPERT_REVIEW_DIR.mkdir(exist_ok=True)

DB_PATH = BASE_DIR / "patents.db"
FAISS_PATH = BASE_DIR / "patents.faiss"
IDS_PATH = BASE_DIR / "patent_ids.json"
NEEDS_PATH = BASE_DIR / "who_tpp_needs_expanded.json"

# Publications corpus (OpenAlex), parallel to patent corpus
PUBLICATIONS_FAISS_PATH = BASE_DIR / "publications.faiss"
PUBLICATIONS_IDS_PATH = BASE_DIR / "publication_ids.json"
PUB_ADAPTIVE_THRESHOLDS_FILE = BASE_DIR / "pub_adaptive_thresholds.json"

PIPELINE_LOG_PATH = OUTPUTS_DIR / "pipeline_log.json"
PIPELINE_LOG_JSONL = OUTPUTS_DIR / "pipeline_log.jsonl"
VALIDATION_PACKET_PATH = OUTPUTS_DIR / "validation_packet.json"
AI_VERDICTS_PATH = OUTPUTS_DIR / "ai_verdicts.json"
COVERAGE_REPORT_PATH = OUTPUTS_DIR / "coverage_report.json"
FAILURE_LOG_PATH = OUTPUTS_DIR / "failure_log.json"
SPECULATIVE_CANDIDATES_PATH = OUTPUTS_DIR / "speculative_candidates.json"

ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY")
USPTO_API_KEY: str | None = os.getenv("USPTO_API_KEY")
NCBI_API_KEY: str | None = os.getenv("NCBI_API_KEY")

# DRY_RUN: when True, LLM calls return realistic mocks and scraper returns
# fixed mock claims. Set to False automatically when API key is present.
DRY_RUN: bool = ANTHROPIC_API_KEY is None

# Pipeline version, increment when prompt templates change in a way that
# would affect verdicts. Cache entries are invalidated per-version.
PIPELINE_VERSION: str = "v3.4"

MODEL_TIER1 = "claude-haiku-4-5-20251001"  # Step 4, cheap binary screen
MODEL_TIER2 = "claude-sonnet-4-6"  # Steps 5-7, deep analysis
MODEL_MODIFICATION = "claude-opus-4-6"  # Step 8, modification pathways

# Step 3 (hybrid retrieval) constants, also used by step10_runner
HYBRID_FAISS_WEIGHT: float = 0.7  # meaning matches a need better than shared words do
HYBRID_BM25_WEIGHT: float = 0.3
# Older names that step3_hybrid still reads
FAISS_WEIGHT: float = HYBRID_FAISS_WEIGHT
BM25_WEIGHT: float = HYBRID_BM25_WEIGHT

DEDUPLICATE_PATENT_FAMILIES: bool = True
FAMILY_ABSTRACT_SIMILARITY_THRESHOLD: float = 0.95
TOP_K: int = 50
RETRIEVAL_SCORE_CUTOFF: float = 0.30  # candidates below this are dropped before Tier 1
EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBEDDING_BATCH_SIZE: int = 16

# Step 4 constants
TIER1_MAX_TOKENS: int = 6144  # room for a batch of 25 papers
TIER1_TEMPERATURE: float = 0.1
# Maximum candidates to screen per need (top N by combined_score)
TIER1_SCREEN_LIMIT: int = 50
# Verdicts with numeric confidence below this are logged separately for review
TIER1_LOW_CONFIDENCE_THRESHOLD: float = 0.6

# Step 5 constants
TIER2_CLAIMS_MAX_TOKENS: int = 4096
TIER2_TEMPERATURE: float = 0.1

# Step 6 credibility scoring
CREDIBILITY_DIMENSIONS = [
    "claim_specificity",
    "performance_specifications",
    "experimental_validation",
    "manufacturing_detail",
]
# Verdicts map to credibility tiers per the pipeline spec
CREDIBILITY_TIER_HIGH_MIN: float = 3.5  # weighted average of at least 3.5 is HIGH
CREDIBILITY_TIER_MEDIUM_MIN: float = 2.0  # at least 2.0 is MEDIUM
# below 2.0 is SPECULATIVE

TIER2_CREDIBILITY_MAX_TOKENS: int = 2048
TIER2_CREDIBILITY_TEMPERATURE: float = 0.1

# Step 7 constraint filter
TIER2_CONSTRAINT_MAX_TOKENS: int = 2048
TIER2_CONSTRAINT_TEMPERATURE: float = 0.0  # deterministic

# Step 8 runs for a PARTIAL_MATCH with at most two uncovered requirements or one violation
MODIFICATION_MAX_UNCOVERED_REQS: int = 2
MODIFICATION_MAX_VIOLATIONS: int = 1
TIER2_MODIFICATION_MAX_TOKENS: int = 16000  # Opus, full input package needs room
TIER2_MODIFICATION_TEMPERATURE: float = 0.2  # slight creativity for pathways

# HTTP / scraper
SCRAPER_TIMEOUT: int = 15
SCRAPER_DELAY_SEC: float = 2.0  # polite crawl delay between requests
SCRAPER_MAX_RETRIES: int = 3

# LLM client retry policy
LLM_MAX_RETRIES: int = 3
LLM_RETRY_BASE_SEC: float = 2.0  # exponential backoff: 2, 8, 32 seconds

# OpenAlex publication corpus

# Publications have no BM25 part, so their semantic score alone has to clear this higher bar
# (applied when the corpus is built and at retrieval).
PUBLICATION_SCORE_THRESHOLD: float = 0.5

# Backstop on publications reaching Tier 2 per need; if it triggers often,
# tighten the threshold or the Tier 1 prompt.
PUBLICATION_MAX_TIER2: int = 25

OPENALEX_BASE_URL: str = "https://api.openalex.org"
OPENALEX_MAILTO: str | None = os.getenv("OPENALEX_MAILTO")
OPENALEX_REQUEST_DELAY: float = 0.12  # seconds between requests (≤10/sec)
OPENALEX_PER_PAGE: int = 200
OPENALEX_MAX_PER_QUERY: int = 5000

# OpenAlex concept per disease keyword, filtered server-side; device needs have
# none and rely on abstract.search.
OPENALEX_CONCEPT_FILTERS: dict[str, str] = {
    "malaria": "C2778048844",
    "tuberculosis": "C2781069245",
    "hiv": "C3013748606",
    "e. coli": "C547475151",
    "escherichia": "C547475151",
    "cholera": "C2780722889",
    "leishmaniasis": "C2776555147",
    "schistosomiasis": "C2776225656",
    "trypanosomiasis": "C2778143080",
    "dengue": "C533803919",
    "hepatitis": "C2776029263",
    "lassa": "C2777427142",
}

# Step 10 runner
# Number of random rejected candidates to include as controls in validation_packet
VALIDATION_CONTROL_SAMPLE: int = 20

# Batch API (Message Batches)
BATCH_MODE: bool = False
BATCH_POLL_INTERVAL: int = 60  # seconds between status polls
BATCH_MAX_WAIT: int = 86400  # 24 hours maximum wait
