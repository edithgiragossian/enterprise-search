
# Enterprise Cross-Encoder Reranking Report

## 1. Executive Summary

- Date: 28 December 2026
- Project: Enterprise Search and RAG System
- Milestone: Step 23 - Cross-Encoder Reranking
- Execution environment: Intel iMac, local CPU
- Implementation and regression validation: PASSED

The enterprise retrieval pipeline has been extended
with a locally executed cross-encoder reranking stage.

The system now supports four retrieval strategies:

- Semantic vector retrieval
- BM25 keyword retrieval
- Weighted reciprocal rank fusion
- Hybrid retrieval with cross-encoder reranking

All 159 retrieval regression tests passed.

The integrated benchmark completed 400 measured
searches with stable rankings across all ten
exploratory queries.

## 2. Engineering Objectives

The objectives of this milestone were to:

- Introduce a second-stage neural relevance model.
- Improve candidate-level relevance discrimination.
- Preserve original retrieval scores and provenance.
- Support configurable relevance threshold filtering.
- Measure the computational cost of reranking.
- Maintain compatibility with existing retrieval engines.
- Operate locally without paid APIs or cloud services.

## 3. Model Selection

Model: cross-encoder/ms-marco-MiniLM-L6-v2

- Architecture: MiniLM cross-encoder
- Parameters: 22,713,601
- Maximum sequence length: 512 tokens
- Model licence: Apache 2.0
- Execution device: CPU
- Weight format: safetensors
- Weight size: approximately 86.66 MiB

Pinned model revision:

ce0834f22110de6d9222af7a7a03628121708969

Expected model weights SHA256:

821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae

The model was selected for its relatively small
computational footprint and compatibility with
the existing Python and PyTorch environment.

No additional Python dependencies were required.

## 4. Execution Environment

- Apple iMac 27-inch, 2020
- Intel Core i7, 8 cores
- 32 GB RAM
- macOS Sonoma 14.6.1
- Python 3.12.10
- PyTorch 2.2.2
- Sentence Transformers 3.3.1
- Transformers 4.46.3
- CPU inference

The model is loaded from the local Hugging Face cache.

No paid inference endpoints are used.

## 5. Retrieval Architecture

```text
User query
    |
    +-- Semantic retrieval: 20 candidates
    |
    +-- BM25 retrieval: 20 candidates
    |
Weighted reciprocal rank fusion
    |
Deduplicated candidate ranking
    |
Select up to 20 candidates
    |
MiniLM cross-encoder scoring
    |
Optional relevance threshold
    |
Return top 5 passages
```

The existing semantic, BM25 and hybrid retrieval
implementations remain unchanged.

The reranking engine wraps the hybrid retrieval
engine and preserves its source metadata.

## 6. Default Configuration

| Parameter | Value |
|---|---:|
| Semantic candidate depth | 20 |
| BM25 candidate depth | 20 |
| RRF smoothing constant | 60 |
| Semantic weight | 1.0 |
| BM25 weight | 1.0 |
| Reranking candidate depth | 20 |
| Reranking batch size | 1 |
| Maximum sequence length | 512 |
| Final result count | 5 |
| Relevance threshold | Disabled |

These are provisional engineering defaults.

They have not been selected through labelled
retrieval relevance optimisation.

## 7. Cross-Encoder Scoring

The cross-encoder jointly processes the query and
each candidate passage.

Unlike independent embedding similarity, the model
can evaluate interactions between query tokens
and passage tokens.

The output is a raw relevance logit.

Higher values indicate greater model-estimated
relevance, but the scores are not calibrated
probabilities.

Scores from semantic retrieval, BM25, RRF and
cross-encoder inference are not directly comparable.

## 8. Model Integrity and Security

The implementation includes:

- Pinned model revision.
- SHA256 verification of model weights.
- Safetensors weight loading.
- Disabled remote model code execution.
- Local-only runtime model loading.
- CPU device verification.
- Evaluation mode and inference mode.
- Model output shape validation.
- Finite score validation.
- Query token budget validation.
- Deterministic resource cleanup.

These controls reduce model-loading risks but do
not constitute a comprehensive security audit.

The existing dependency versions remain subject
to future compatibility and security review.

## 9. CPU Inference Benchmark

The independent CPU benchmark evaluated:

- 15 batch-size and candidate-depth configurations.
- Candidate depths of 10, 20 and 40.
- Batch sizes of 1, 2, 4, 8 and 16.
- Three repetitions per configuration.
- 45 measured runs.
- 1,050 measured query-passage pairs.
- Random seed 42.

Measurement duration: 19.99 seconds.

### Mean latency by configuration

All values are milliseconds.

| Depth | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---:|---:|---:|---:|---:|---:|
| 10 | 184.92 | 186.60 | 176.87 | 169.49 | 172.93 |
| 20 | 348.80 | 427.14 | 394.69 | 375.39 | 399.57 |
| 40 | 646.98 | 789.74 | 789.30 | 752.43 | 844.87 |

### Fastest measured configurations

| Depth | Batch | Mean latency | Pairs/sec |
|---:|---:|---:|---:|
| 10 | 8 | 169.49 ms | 59.00 |
| 20 | 1 | 348.80 ms | 57.34 |
| 40 | 1 | 646.98 ms | 61.83 |

All tested configurations passed numerical score
consistency and ranking stability checks.

The benchmark supports batch size 1 as the
provisional default for candidate depth 20.

The results are hardware-specific and based on
a single query and deterministic candidate sample.

## 10. Token Budget Management

The cross-encoder uses a maximum combined sequence
length of 512 tokens.

The query is preserved while candidate passages
may be truncated when required.

The engine records:

- Query token count.
- Available passage token budget.
- Original query-passage token counts.
- Number of truncated pairs.

Original source text and character offsets are
preserved in the retrieval response.

A truncated passage may contain source content
that was not evaluated by the cross-encoder.

## 11. Ranking and Provenance

The reranking engine preserves:

- Chunk ID
- Document ID
- Document title
- Source and file path
- Document type metadata
- Character offsets
- Original semantic rank and score
- Original BM25 rank and score
- Original RRF rank and score
- Retriever provenance
- Cross-encoder relevance score
- Final rank
- Rank change

Duplicate candidate chunks are rejected.

Equal cross-encoder scores are resolved using
the original retrieval rank and chunk identity.

Multiple chunks from the same document are allowed.

## 12. Relevance Threshold Filtering

The engine supports an optional raw score threshold.

The threshold is disabled by default.

An exploratory irrelevant query was evaluated:

zznonexistentkeywordxyz123

Without threshold filtering, three results were
returned with the following scores:

- -7.374497
- -9.068163
- -9.532570

With a threshold of zero, no results were returned.

This demonstrates functional evidence rejection.

It does not establish that zero is an appropriate
production threshold.

Threshold calibration requires labelled relevant
and irrelevant examples.

## 13. Qualitative Retrieval Observations

### Model deployment requirements

The cross-encoder promoted the Model Serving
Standard from RRF rank 4 to final rank 2.

However, a commercial dossier was ranked first,
despite the Model Serving Standard appearing
more directly relevant to the query.

This demonstrates that reranking does not
guarantee improved relevance.

### Rollback

Three operational runbooks were promoted:

| Passage | RRF rank | Final rank |
|---|---:|---:|
| Canary, A/B and Fallback Runbook | 15 | 1 |
| Rollback and Post-change Validation | 3 | 2 |
| Mixed-workload Scheduler Runbook | 7 | 3 |

The returned passages contained explicit
rollback procedures.

These observations are qualitative and are not
formal retrieval accuracy measurements.

## 14. Integrated Benchmark Methodology

The benchmark compares four retrieval strategies
using a shared persistent engine.

- Ten exploratory queries.
- Ten repetitions per query.
- Four retrieval strategies.
- 400 measured searches.
- 100 measured searches per strategy.
- 20 warm-up searches excluded.
- Randomised query and strategy execution order.
- Random seed 42.
- Sequential CPU execution.
- Final retrieval depth of five.

The same exploratory queries were used in the
previous hybrid retrieval benchmark.

Model initialisation is excluded from measured
search latency.

## 15. Integrated Performance Results

Engine initialisation: 2,004.34 ms.

Total measured benchmark duration: 70.57 seconds.

Latency values are milliseconds.

| Strategy | Mean | P50 | P95 | P99 | QPS |
|---|---:|---:|---:|---:|---:|
| Semantic | 26.01 | 24.95 | 30.54 | 31.86 | 38.45 |
| BM25 | 68.92 | 69.15 | 144.50 | 205.07 | 14.51 |
| Hybrid | 113.92 | 110.59 | 241.53 | 284.44 | 8.78 |
| Reranked | 496.72 | 485.04 | 620.61 | 689.98 | 2.01 |

QPS represents sequential search throughput
estimated from mean measured latency.

It is not concurrent production serving capacity.

Reranked retrieval was approximately 4.36 times
slower than hybrid retrieval in this benchmark.

Mean additional latency: 382.80 ms.

## 16. Component-Level Performance

| Component | Mean ms | P95 ms |
|---|---:|---:|
| Hybrid retrieval | 111.00 | 212.27 |
| Reranking | 385.49 | 439.74 |
| Tokenisation | 27.94 | 30.48 |
| Model inference | 356.50 | 409.69 |
| Final ranking | 0.44 | 0.50 |
| Internal total | 496.70 | 620.59 |

The reranking stage includes tokenisation,
inference, ranking and validation overhead.

Component timings are nested and must not
all be added together.

Cross-encoder inference accounts for approximately
71.8 percent of mean integrated retrieval latency.

It is the primary measured performance bottleneck.

## 17. Ranking Stability

| Strategy | Stable queries |
|---|---:|
| Semantic | 10/10 |
| BM25 | 10/10 |
| Hybrid | 10/10 |
| Reranked | 10/10 |

All four strategies returned identical ordered
chunk identities across repeated executions
of each exploratory query.

This establishes ranking repeatability for the
measured workload, not universal determinism.

## 18. Hybrid and Reranked Result Comparison

- Paired comparisons: 100
- Mean chunk Jaccard similarity: 0.230159
- Mean document Jaccard similarity: 0.293730
- Top-ranked result change rate: 90 percent
- Mean new top-five chunks: 3.2
- Mean additional latency: 382.799950 ms

On average, 64 percent of the five reranked
result positions contained chunks absent from
the original hybrid top five.

The reranker substantially changes the selected
evidence.

Ranking differences do not establish accuracy
improvement.

## 19. Automated Regression Validation

| Test suite | Passed | Duration |
|---|---:|---:|
| Semantic retrieval | 20 | 4.257s |
| BM25 keyword retrieval | 45 | 8.702s |
| Hybrid retrieval | 51 | 11.349s |
| Cross-encoder reranking | 43 | 7.564s |
| Total | 159 | 31.872s |

All four test suites passed during the
combined regression validation.

Reranking test coverage includes:

- Ranking and input validation: 17 tests
- Model inference and compatibility: 10 tests
- Integrated retrieval: 13 tests
- Resource lifecycle management: 3 tests

Python syntax compilation passed.

Dependency compatibility check:

No broken requirements found.

The test suite was executed using explicit
unittest discovery.

## 20. Data and Index Integrity

Both the CPU and integrated benchmarks completed
successfully.

The integrated benchmark verified that the
source dataset and BM25 index fingerprints
remained unchanged during execution.

Result counts, unique chunk identities,
score validity and rank ordering were validated.

The Qdrant storage fingerprint was not checked
by this benchmark.

## 21. Reproducibility

Verify the cached reranking model:

```bash
python verify_reranker.py
```

Run the independent CPU benchmark:

```bash
python benchmark_reranker.py
```

Execute an integrated search:

```bash
python reranker.py --query "rollback" --top-k 5
```

Execute automated reranking tests:

```bash
python -m unittest discover -s . -p "test_reranker.py" -v
```

Run the integrated benchmark:

```bash
python benchmark_reranked_search.py --repetitions 10 --warmup 5
```

Verify dependencies:

```bash
python -m pip check
```

## 22. Benchmark Artifacts

Independent CPU benchmark:

data/evaluation/reranker_cpu_benchmark.json

Recorded SHA256:

9709d75e379874f33660c0011383e2fe721e5b6c10a538792e116504826df2e2

Integrated benchmark:

data/evaluation/reranked_search_benchmark.json

Recorded SHA256:

fe55dc9fd8d1ee40464b11fe9f26870828b9ee21339f2f23864bdc80a9457d87

The benchmark artifacts remain local under
the Git-ignored data directory.

Future benchmark executions may produce
different timings and report fingerprints.

## 23. Implementation Files

- verify_reranker.py
- benchmark_reranker.py
- reranker.py
- test_reranker.py
- benchmark_reranked_search.py
- RERANKING_REPORT.md

## 24. Limitations

- Exploratory queries do not have relevance labels.
- Retrieval accuracy improvements remain unproven.
- Raw relevance scores are not probabilities.
- Relevance thresholds are not calibrated.
- Candidate depth is a provisional configuration.
- Relevant evidence outside the candidate pool
  cannot be recovered by the reranker.
- Multiple chunks from one document may reduce
  document diversity.
- P99 estimates use only 100 samples per strategy.
- Concurrent serving capacity was not evaluated.
- Results are specific to the local hardware,
  software environment and development corpus.
- No answer generation is included in the benchmark.
- Model and dependency security controls are
  not a substitute for a full security audit.

## 25. Future Engineering Work

- Integrate a local generative language model.
- Implement retrieval-augmented answer generation.
- Implement verifiable source citations.
- Evaluate retrieval using labelled questions.
- Evaluate factuality and evidence coverage.
- Calibrate relevance thresholds.
- Compare candidate depth configurations.
- Investigate inference performance optimisation.
- Implement API serving and monitoring.

## 26. Milestone Conclusion

The cross-encoder reranking stage has been
implemented and validated successfully.

The enterprise search system supports four
retrieval strategies across 1,000 development
documents and 11,999 indexed chunks.

All 159 retrieval regression tests passed.

The integrated benchmark achieved mean reranked
retrieval latency of 496.72 ms on the local
Intel CPU environment.

The implementation provides the retrieval
foundation required for the next milestone:
local language model integration.

Additional software and inference service costs:
AUD $0.00.
