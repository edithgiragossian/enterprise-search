# Enterprise Embedding and Semantic Retrieval Report

## 1. Objective

Implement a reproducible, persistent and recoverable
enterprise embedding pipeline and semantic search engine
using local open-source infrastructure.

## 2. Configuration

| Parameter | Value |
|---|---|
| Dataset | EnterpriseRAG-Bench |
| Source | Confluence |
| Documents | 1,000 |
| Chunking strategy | Fixed-token |
| Normalisation version | V2 |
| Configuration | B |
| Chunk size | 256 tokens |
| Overlap | 50 tokens |
| Total chunks | 11,999 |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector dimensions | 384 |
| Distance metric | Cosine |
| Embedding normalisation | Enabled |
| Model batch size | 8 |
| Database write batch | 128 |
| Collection | enterprise_fixed_v2_b |
| Execution device | CPU |
| Database mode | Local persistent |

## 3. Hardware

- Apple iMac 27-inch (2020)
- Intel Core i7, 8 cores
- 32 GB RAM
- macOS Sonoma 14.6.1
- Python 3.12.10

## 4. Architecture

Fixed-token chunks
    -> BGE embedding model
    -> Vector validation
    -> Deterministic point identities
    -> Persistent Qdrant storage
    -> Query embedding
    -> Cosine similarity retrieval
    -> Ranked results with source metadata

## 5. Embedding Batch Benchmark

Sample size: 128 chunks.

| Batch size | Chunks/sec | Estimated full run |
|---|---:|---:|
| 8 | 27.82 | 7.19 min |
| 16 | 26.33 | 7.60 min |
| 32 | 26.71 | 7.49 min |
| 64 | 23.06 | 8.67 min |

Batch size 8 achieved the highest observed throughput.
Single benchmark runs do not establish optimal performance.

## 6. Full Embedding Pipeline Results

| Metric | Result |
|---|---:|
| Expected vectors | 11,999 |
| Indexed vectors | 11,999 |
| Vector dimensions | 384 |
| Embedding time | 454.74 seconds |
| Indexing time | 10.48 seconds |
| Total processing time | 465.23 seconds |
| Total processing time | 7.75 minutes |
| Overall throughput | 25.79 chunks/sec |
| Pending chunks after rerun | 0 |

Embedding generation accounted for approximately
97.75% of measured processing time.

Processing time excludes initial model loading and
final database validation.

## 7. Independent Database Validation

| Check | Result |
|---|---|
| Source dataset integrity | PASSED |
| Manifest validation | PASSED |
| Collection configuration | PASSED |
| Exact database count | PASSED |
| Complete payload integrity | PASSED |
| Stored vector integrity | PASSED |
| Document coverage | PASSED |
| Sample embedding reproducibility | PASSED |
| Original prototype collection count | PASSED |

Records validated: 11,999.

Documents represented: 1,000.

Minimum vector norm: 0.99999988.

Maximum vector norm: 1.00000012.

Reproducibility sample: 32 embeddings.

Minimum cosine similarity: 0.99999994.

Mean cosine similarity: 1.00000004.

Maximum cosine similarity: 1.00000012.

Validation duration: 5.71 seconds.

Values slightly above one reflect floating-point rounding.

## 8. Interrupted-Run Recovery

An isolated temporary database simulated an interruption
after one successfully indexed batch.

| Metric | Result |
|---|---:|
| Test chunks | 257 |
| Represented documents | 21 |
| Persisted before interruption | 128 |
| Embeddings generated after restart | 129 |
| Final unique vectors | 257 |

All recovery checks passed:

- Partial persistence
- Interrupted-run recovery
- Existing vector preservation
- Existing payload preservation
- Final record integrity
- Completed-run idempotency
- Avoidance of unnecessary model loading
- Temporary database cleanup

This verifies controlled application-level recovery,
not sudden power-loss or database corruption recovery.

## 9. Enterprise Semantic Search

Implemented capabilities:

- Reusable semantic search engine class
- Persistent model loading within a session
- Query validation and token-limit enforcement
- BGE retrieval instruction
- Configurable Top-K retrieval
- Document-type filtering
- Document-ID filtering
- Combined metadata filters
- Optional similarity threshold
- Structured JSON responses
- Document and chunk identities
- Source file references
- Normalised-text character offsets
- Latency instrumentation
- Database connection management
- Explicit default tokenizer parallelism configuration

## 10. Exploratory Search Results

| Query | Embedding | Retrieval | Total |
|---|---:|---:|---:|
| Incident escalation procedure | 514.50 ms | 36.32 ms | 551.50 ms |
| Model inference service outages | 11.83 ms | 14.29 ms | 26.43 ms |
| Model deployment requirements | 13.55 ms | 14.36 ms | 28.19 ms |

Model and database initialisation: 1791.66 ms.

Mean subsequent-query latency: 27.31 ms.

All three searches returned three distinct documents.

The latency difference is consistent with warm-up
effects, but its precise cause has not been established.

Exploratory searches do not establish formal retrieval
accuracy or production latency guarantees.

## 11. Automated Semantic Search Testing

Framework: Python unittest.

| Metric | Result |
|---|---:|
| Tests executed | 20 |
| Tests passed | 20 |
| Failures | 0 |
| Errors | 0 |
| Initial execution time | 3.553 seconds |
| Final execution time | 4.752 seconds |

Coverage includes input validation, ranking, result
integrity, metadata filtering, similarity thresholds,
repeatability, JSON serialisation, latency instrumentation
and closed-engine behaviour.

The final execution also passed without a manually
exported tokenizer environment variable.

Python compilation and dependency integrity checks passed.

## 12. Reproduction

Run from the project root with the virtual environment
activated and the required local data available.

    python embed_documents.py
    python validate_embeddings.py
    python test_embedding_recovery.py
    python -m unittest -v test_semantic_search

Interactive search:

    python semantic_search.py --top-k 3

Single-query JSON output:

    python semantic_search.py --query "What are the requirements for model deployment?" --top-k 3 --json

## 13. Limitations

- Local Qdrant mode rather than server deployment.
- One provisional chunking configuration indexed.
- Model weights are not pinned to an exact revision.
- Embedding regeneration validates a sample only.
- Metadata classification is heuristic.
- Character offsets refer to normalised text.
- Chunk-level retrieval may return duplicate documents.
- Formal retrieval accuracy remains unevaluated.
- No production-scale concurrency or latency benchmark.
- No keyword retrieval, hybrid retrieval or reranking yet.
- JSON response tests do not independently test the CLI.
- Closed-engine tests do not independently verify live connection release.

## 14. Cost

Additional software and service costs: AUD $0.00.

Existing hardware and electricity are excluded.

## 15. Status

Completed: enterprise embedding, persistent indexing,
database integrity validation, controlled recovery,
semantic retrieval and automated functional testing.

Next milestone: BM25 keyword retrieval.
