
# Enterprise Hybrid Retrieval Engineering Report

## 1. Executive Summary

Completed: 26 December 2026

This milestone implements configurable hybrid retrieval
using semantic vector search, BM25 keyword retrieval,
and weighted Reciprocal Rank Fusion (RRF).

The implementation operates entirely locally and reuses
the existing validated semantic and BM25 indexes.

Key achievements:

- 1,000 enterprise documents
- 11,999 indexed chunks
- Three retrieval mechanisms
- Configurable weighted rank fusion
- 51 passing hybrid retrieval tests
- 300 measured comparative searches
- 100% observed ranking stability
- Mean hybrid retrieval latency of 106.49 ms
- No additional software dependencies or paid services

## 2. Architecture

Query
  -> Semantic retrieval (Qdrant)
  -> BM25 retrieval (SQLite)
  -> Candidate deduplication
  -> Weighted Reciprocal Rank Fusion
  -> Ranked results with source provenance

Both retrieval engines use the same fixed-token
chunking baseline: normalisation v2, configuration B.

The hybrid engine executes both retrievers sequentially.

## 3. Reciprocal Rank Fusion

The weighted RRF score is calculated as:

    RRF(d) = sum(weight_i / (k + rank_i(d)))

A retriever contributes zero when a candidate is absent
from its ranking.

Default configuration:

| Parameter | Value |
|---|---:|
| RRF constant | 60 |
| Semantic weight | 1.0 |
| BM25 weight | 1.0 |
| Semantic candidate depth | 20 |
| BM25 candidate depth | 20 |
| Final result count | 5 |

Raw semantic and BM25 scores are preserved for
diagnostics but are not directly combined.

Candidates are deduplicated using their chunk IDs.
Equal fusion scores are resolved deterministically
using chunk IDs.

These parameters are provisional and have not yet
been optimised against labelled relevance judgments.

## 4. Implementation Files

- hybrid_search.py
- test_hybrid_search.py
- benchmark_hybrid_search.py

Existing semantic and BM25 implementations are reused.

No re-embedding or index reconstruction was required.

## 5. Source Provenance

Hybrid results preserve:

- Chunk ID
- Document ID
- Document title
- Source system
- Source file path
- Document type candidates
- Character offsets
- Original chunk text
- Semantic rank and score
- BM25 rank and score
- Individual RRF contributions
- Matched lexical terms
- Retriever provenance

Shared candidate payloads are checked for consistency.

## 6. Error Handling and Resource Management

The implementation includes:

- Query and configuration validation
- Candidate rank validation
- Nonfinite score rejection
- Duplicate candidate rejection
- Shared payload consistency checks
- Metadata filtering
- Explicit retrieval failure propagation
- Context-managed resource cleanup
- Partial initialisation cleanup
- JSON-compatible responses

A retrieval engine failure is not silently converted
into a successful partial hybrid response.

An empty candidate list is distinguished from an
actual retrieval failure.

## 7. Automated Testing

Final hybrid test execution:

| Metric | Result |
|---|---:|
| Total tests | 51 |
| Passed | 51 |
| Failed | 0 |
| Pass rate | 100% |
| Execution time | 11.553 seconds |

Test coverage includes mathematical correctness,
candidate accounting, filtering, provenance,
repeatability, failure propagation, recovery,
resource cleanup and command-line JSON output.

Two initial repeatability assertions failed because
the complete result dictionaries were compared
using exact equality.

The observed differences were consistent with
floating-point variation in semantic similarity scores.

The test methodology was corrected to use:

- Relative tolerance: 1e-7
- Absolute tolerance: 1e-8

Tolerance applies only to semantic similarity scores.

Chunk IDs, document IDs, rankings, source payloads,
BM25 scores and RRF scores remain subject to exact
comparison.

All 51 tests passed after the correction.

No retrieval engine changes or test removals were
required.

Previously completed retrieval suites:

| Suite | Passing tests |
|---|---:|
| Semantic retrieval | 20 |
| BM25 retrieval | 45 |
| Hybrid retrieval | 51 |
| Combined | 116 |

These results represent separate completed test
runs rather than one combined regression run.

## 8. Benchmark Environment

- Intel iMac, 2020
- Intel Core i7, 8 cores
- 32 GB RAM
- macOS Sonoma
- Python 3.12.10
- CPU-based embedding inference
- Local Qdrant vector storage
- Local SQLite BM25 index

No external inference API or cloud service was used.

## 9. Benchmark Methodology

The benchmark compares semantic, BM25 and hybrid
retrieval using an identical exploratory query workload.

Configuration:

| Parameter | Value |
|---|---:|
| Unique queries | 10 |
| Repetitions per query | 10 |
| Retrieval mechanisms | 3 |
| Measured searches per engine | 100 |
| Total measured searches | 300 |
| Warm-up searches per engine | 5 |
| Total warm-up searches | 15 |
| Final top K | 5 |
| Random seed | 42 |

Query and engine execution order are randomised
using a deterministic seed.

Measurements are sequential and interleaved.

Engine initialisation and warm-up are excluded from
the measured search latency.

Percentiles use linear interpolation.

Sequential queries per second are calculated from
the sum of measured search latencies.

## 10. Exploratory Query Workload

1. What is the incident escalation procedure?
2. How are model inference service outages handled?
3. What are the requirements for model deployment?
4. model deployment requirements
5. rollback
6. SLO
7. How should customer-managed encryption keys be rotated?
8. What evidence is required for security audits?
9. How is inference capacity forecast and allocated?
10. zznonexistentkeywordxyz123

These queries do not have formal relevance labels
and are not used to establish retrieval accuracy.

## 11. Preliminary Benchmark

The preliminary smoke test completed 30 measured
searches in 2.07 seconds.

| Engine | Mean latency (ms) |
|---|---:|
| Semantic | 28.51 |
| BM25 | 77.54 |
| Hybrid | 101.20 |

All benchmark validation checks passed.

The single-repetition ranking stability measurement
does not establish repeatability.

## 12. Full Comparative Benchmark

Engine initialisation: 1922.82 ms

Measurement duration: 20.34 seconds

All 300 measured searches completed successfully.

| Metric | Semantic | BM25 | Hybrid |
|---|---:|---:|---:|
| Mean latency (ms) | 26.81 | 70.05 | 106.49 |
| P50 latency (ms) | 25.44 | 64.42 | 107.71 |
| P95 latency (ms) | 30.63 | 171.87 | 201.39 |
| P99 latency (ms) | 31.06 | 193.86 | 225.94 |
| Sequential QPS | 37.30 | 14.28 | 9.39 |
| Stable queries | 10/10 | 10/10 | 10/10 |

Ranking stability compares ordered chunk IDs across
ten repetitions of each query.

The observed 100% stability applies to this workload
and is not a universal determinism guarantee.

## 13. Hybrid Component Latency

| Component | Mean (ms) | P95 (ms) |
|---|---:|---:|
| Semantic retrieval | 27.914 | 30.814 |
| BM25 retrieval | 78.174 | 175.654 |
| RRF fusion | 0.373 | 0.517 |
| Internal total | 106.467 | 201.367 |

BM25 accounts for approximately 73.43% of mean
internal hybrid retrieval latency.

RRF fusion accounts for approximately 0.35%.

BM25 is therefore the primary measured hybrid
retrieval bottleneck for this workload.

Component percentiles are not additive.

## 14. Hybrid Candidate Statistics

| Metric | Mean |
|---|---:|
| Semantic candidates | 20.0 |
| BM25 candidates | 18.0 |
| Shared candidates | 1.9 |
| Semantic-only candidates | 18.1 |
| BM25-only candidates | 16.1 |
| Unique candidates | 36.1 |
| Duplicates removed | 1.9 |
| Candidate Jaccard similarity | 5.12% |

The mean BM25 candidate count is reduced by the
deliberately unmatched lexical query.

The low candidate overlap demonstrates different
retrieval behaviour between the two mechanisms.

It does not independently demonstrate improved
relevance or recall.

## 15. Top-K Result Overlap

| Comparison | Chunk Jaccard | Document Jaccard |
|---|---:|---:|
| Semantic vs BM25 | 4.44% | 7.90% |
| Semantic vs Hybrid | 39.25% | 44.27% |
| BM25 vs Hybrid | 25.67% | 25.56% |

Overlap measurements are calculated across matched
query and repetition combinations.

Jaccard similarity measures set overlap rather
than ranking quality.

## 16. Qualitative Retrieval Observations

For model deployment requirements, semantic retrieval
ranked the Model Serving Standard first.

BM25 ranked the Financial Services Messaging
Framework first for the natural-language query.

Hybrid retrieval ranked the Model Metadata Schema
PRD first.

The hybrid result contains relevant information about
model versioning, compatibility, runtime requirements
and rollout eligibility.

For customer-managed encryption key rotation,
hybrid retrieval ranked the Self-service Tenant
Provisioning and KMS Rotation Patterns document first.

These observations are exploratory and do not
establish that hybrid retrieval is consistently
more accurate than standalone retrieval.

## 17. Insufficient-Evidence Behaviour

The deliberately unmatched query returned:

- Semantic: a nearest-neighbour result
- BM25: no results
- Hybrid: a semantic result

This demonstrates that nearest-neighbour retrieval
can return candidates even when relevant evidence
may not exist.

Future stages will investigate relevance thresholds,
cross-encoder reranking and answer abstention.

## 18. Data Integrity and Reproducibility

Source dataset fingerprint: unchanged.

BM25 index fingerprint: unchanged.

Python dependency compatibility: passed.

Benchmark report:

    data/evaluation/hybrid_benchmark.json

Report size: approximately 873 KB.

Full benchmark report SHA256:

    20c8a88fb3af4c5925fbd1d0cf347ff88fe524ebf8dd455c6b7662fcca71472b

The report contains individual measurements,
environment information, configuration, rankings,
candidate statistics and aggregate metrics.

Generated benchmark data is excluded from Git
through the existing data directory ignore rule.

Qdrant storage files were not independently
fingerprinted during this benchmark.

## 19. Reproduction Commands

Activate the project virtual environment.

Compile implementation files:

    python -m py_compile hybrid_search.py test_hybrid_search.py benchmark_hybrid_search.py

Run automated hybrid tests:

    python -m unittest -v test_hybrid_search

Run preliminary benchmark:

    python -u benchmark_hybrid_search.py --repetitions 1 --warmup 1

Run full benchmark:

    python -u benchmark_hybrid_search.py --repetitions 10 --warmup 5

Validate installed dependencies:

    python -m pip check

Each successful benchmark replaces the previous
generated JSON benchmark report.

## 20. Limitations

- Only ten unique exploratory queries were used.
- Formal relevance labels were not evaluated.
- Retrieval accuracy improvements remain unproven.
- P99 is exploratory with 100 samples per engine.
- Sequential QPS is not concurrent serving capacity.
- Repeated queries may benefit from caching.
- Hybrid retrieval uses deeper internal candidate pools.
- Engine initialisation is excluded from query latency.
- Results apply to the current local corpus and hardware.
- Qdrant local mode is not a production server benchmark.
- RRF parameters have not been relevance-tuned.
- Semantic retrieval does not yet reject all irrelevant queries.
- End-to-end RAG generation latency is not measured.

## 21. Next Milestone

Step 23: Cross-Encoder Reranking

The next stage will introduce a local reranking model
to score query-candidate relevance more directly.

Subsequent labelled evaluation will compare semantic,
BM25, hybrid and reranked retrieval using consistent
relevance metrics.

## 22. Cost

Additional software dependencies: none.

Paid APIs: none.

Cloud infrastructure: none.

Additional software and service costs: AUD 0.00.

Local electricity consumption is not included.

## 23. Conclusion

The hybrid retrieval implementation and exploratory
benchmark have completed successfully.

The system now supports three independently tested
retrieval mechanisms, configurable rank fusion,
candidate provenance and reproducible performance
measurement.

The current implementation provides a validated
engineering baseline for cross-encoder reranking
and formal retrieval quality evaluation.
