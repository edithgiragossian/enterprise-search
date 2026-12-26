
# BM25 Keyword Retrieval — Implementation and Validation Report

## 1. Overview

- Project: Enterprise Search & RAG System
- Dataset: EnterpriseRAG-Bench v1.0.0
- Source: Confluence
- Completion date: 26 December 2026
- Milestone: Step 21 — BM25 Keyword Retrieval
- Execution environment: Local CPU
- Additional software and service costs: AUD $0.00

## 2. Objectives

Implement a persistent lexical retrieval engine to complement
the existing semantic vector retrieval system.

The implementation provides:

- Technical keyword and identifier matching.
- BM25 relevance scoring.
- Persistent SQLite inverted indexing.
- Metadata-based filtering.
- Deterministic ranking.
- Structured JSON responses.
- Independent index validation.
- Automated mathematical and functional testing.

## 3. Technical Architecture

The retrieval engine uses Python and SQLite without additional
third-party dependencies.

Source dataset:

    data/processed/chunks/fixed_v2_B.jsonl

Persistent index:

    data/processed/bm25_fixed_v2_B.sqlite

Implementation modules:

- keyword_search.py
- validate_keyword_index.py
- test_keyword_search.py

The inverted index contains five primary tables:

| Table | Purpose |
|---|---|
| metadata | Index configuration and corpus statistics |
| chunks | Chunk identities, lengths and source payloads |
| terms | Vocabulary and document frequencies |
| postings | Term-to-chunk mappings and term frequencies |
| chunk_types | Document-type filtering associations |

## 4. BM25 Configuration

| Parameter | Value |
|---|---|
| Algorithm | BM25 |
| k1 | 1.5 |
| b | 0.75 |
| Tokenizer | technical_lexical_v1 |
| Schema version | 1 |
| Default top-k | 5 |
| Maximum top-k | 100 |
| Maximum query characters | 10,000 |
| Maximum lexical query tokens | 256 |
| Ranking tie-breaker | Chunk ID |

The parameters are provisional baseline settings.
They have not been optimised against evaluation questions.

## 5. Technical Tokenisation

The tokenizer applies:

- Unicode NFKC normalisation.
- Case folding.
- Technical identifier preservation.
- Component extraction from compound identifiers.
- Query-term deduplication during scoring.

Examples:

| Input | Generated tokens |
|---|---|
| SLO | slo |
| api.v1.generate | api.v1.generate, api, v1, generate |
| read-only | read-only, read, only |
| ERR_CONNECTION_TIMEOUT | err_connection_timeout, err, connection, timeout |

Stop-word removal and stemming are not enabled in this baseline.

## 6. Index Construction Results

| Metric | Result |
|---|---:|
| Source documents | 1,000 |
| Indexed chunks | 11,999 |
| Lexical tokens | 1,742,266 |
| Vocabulary size | 60,985 |
| Postings | 1,323,106 |
| Empty-token chunks | 0 |
| Average lexical chunk length | 145.20 |
| Build duration | 24.64 seconds |
| Index size | 264.43 MiB |
| Build throughput | 486.97 chunks/second |

The index was successfully reopened and validated without
rebuilding.

## 7. Data Fingerprints

Source dataset SHA-256:

    e9aa55142199ddb539d6217a72612d6cc7d995efc4189d64ae675c4ad7a85493

Baseline SQLite index SHA-256:

    6a363b630cef4ad1dac1d6ef10275293dfa855d0538a7356024103dba57be347

The SQLite fingerprint remained unchanged after exploratory
retrieval and independent validation.

The database is excluded from Git through the data/ ignore rule.

## 8. Exploratory Retrieval Performance

Engine initialisation: 15.88 ms.

| Query | Candidates | Results | Unique documents | Latency |
|---|---:|---:|---:|---:|
| What is the incident escalation procedure? | 9,392 | 3 | 3 | 83.91 ms |
| How are model inference service outages handled? | 8,064 | 3 | 3 | 62.98 ms |
| What are the requirements for model deployment? | 11,365 | 3 | 2 | 128.24 ms |
| rollback | 2,298 | 3 | 3 | 12.81 ms |
| SLO | 1,760 | 3 | 2 | 11.05 ms |
| zznonexistentkeywordxyz123 | 0 | 0 | 0 | 0.14 ms |
| model deployment requirements | 5,613 | 3 | 2 | 34.39 ms |

The results are exploratory observations, not controlled
production latency benchmarks.

## 9. Semantic Retrieval Comparison

| Query | Semantic latency | BM25 latency |
|---|---:|---:|
| Incident escalation procedure | 551.50 ms | 83.91 ms |
| Model inference service outages | 26.43 ms | 62.98 ms |
| Model deployment requirements | 28.19 ms | 128.24 ms |

The semantic measurements were collected during Step 20.

The measurements were not collected under identical warm-up
conditions and do not establish a general performance winner.

## 10. Query Formulation Experiment

Two formulations of the deployment requirements question
were compared.

| Metric | Natural language | Keywords only |
|---|---:|---:|
| Query terms | 7 | 3 |
| Candidate chunks | 11,365 | 5,613 |
| Latency | 128.24 ms | 34.39 ms |
| Unique returned documents | 2 | 2 |

Observed differences:

- Candidate reduction: 50.61%.
- Latency reduction: 73.18%.
- Observed speedup: approximately 3.73x.

This single-query comparison does not establish a general
performance improvement or retrieval-quality improvement.

## 11. Qualitative Retrieval Observations

The exploratory tests identified several limitations:

1. Common query terms increase candidate-set size.
2. Lexical ambiguity can produce contextually weak results.
3. Multiple overlapping chunks can originate from one document.
4. Shorter queries can improve observed latency without
   necessarily improving relevance.
5. Technical keywords and acronyms produced useful matches.
6. A nonexistent keyword correctly returned no results.

These findings motivate hybrid retrieval, cross-encoder
reranking and potential document-aware diversification.

Formal retrieval accuracy has not yet been measured.

## 12. Independent Index Validation

The independent validator reconstructs the expected lexical
index directly from the source JSONL dataset.

| Validation category | Result |
|---|---|
| Source fingerprint | PASSED |
| Baseline database fingerprint | PASSED |
| SQLite integrity | PASSED |
| Foreign-key integrity | PASSED |
| Source payload equality | PASSED |
| Chunk identity | PASSED |
| Lexical token counts | PASSED |
| Vocabulary coverage | PASSED |
| Document frequencies | PASSED |
| Term frequencies | PASSED |
| Posting coverage | PASSED |
| Metadata associations | PASSED |
| Corpus statistics | PASSED |
| Index configuration | PASSED |
| Database unchanged | PASSED |

Verified quantities:

- Documents: 1,000.
- Chunks: 11,999.
- Lexical tokens: 1,742,266.
- Vocabulary: 60,985.
- Postings: 1,323,106.
- Document-type associations: 8,080.
- Validation duration: 12.03 seconds.

Overall result: PASSED.

## 13. Automated Test Results

| Test category | Passed |
|---|---:|
| Tokenisation | 7 |
| Keyword search and mathematical correctness | 36 |
| Index lifecycle and recovery | 2 |
| Total | 45 |

- Failed tests: 0.
- Test errors: 0.
- Execution duration: 8.588 seconds.
- Test result: OK.

Coverage includes:

- BM25 and IDF formula verification.
- Term-frequency saturation.
- Length normalisation.
- Brute-force reference implementation equivalence.
- Filtered reference implementation equivalence.
- Deterministic ranking and tie-breaking.
- Invalid input handling.
- Metadata filtering.
- Payload integrity.
- SQL injection resistance.
- Read-only database protection.
- JSON serialisation.
- Command-line execution.
- Index construction, reuse and rebuilding.
- Controlled interruption recovery.
- Database connection cleanup.

## 14. Reliability and Security

The implementation uses parameterised SQL queries and
read-only database connections for retrieval.

Index construction uses a temporary database and atomic
replacement to protect an existing index during rebuilding.

Recovery testing uses an isolated temporary database rather
than the enterprise baseline index.

Generated databases and source datasets remain excluded
from version control.

Dependency validation reported no broken requirements.

## 15. Reproduction Commands

Build or reuse the index:

    python -u keyword_search.py --build

Run interactive keyword search:

    python -u keyword_search.py --top-k 3

Run structured retrieval:

    python keyword_search.py --query "rollback" --json

Run independent validation:

    python -u validate_keyword_index.py

Run automated tests:

    python -m unittest -v test_keyword_search

## 16. Limitations

- BM25 parameters remain provisional.
- Stop-word filtering and stemming are not implemented.
- Retrieval relevance has not been formally evaluated.
- Exploratory timings are not P95 or P99 benchmarks.
- The index stores complete chunk payloads, increasing storage.
- Index construction and reference validation use in-memory
  data structures that may require redesign at larger scale.
- The independent tokenizer follows the same specified rules
  and does not establish that those rules are optimal.
- The validator pins the current baseline database fingerprint.
- Reference equivalence covers tested queries, not every
  possible query.
- Recovery testing simulates a controlled interruption,
  not sudden power loss or storage failure.
- Index reuse checks stored metadata and internal integrity;
  the separate validator checks the current source fingerprint.
- Document-level diversification is not implemented.

## 17. Conclusion

The persistent BM25 keyword retrieval engine has been
implemented and independently validated.

All 45 automated tests passed.

The system now provides two independently validated
retrieval mechanisms:

- Dense semantic vector retrieval.
- Sparse lexical BM25 retrieval.

The next milestone combines both mechanisms using
Reciprocal Rank Fusion.

Technical implementation status: COMPLETE.
