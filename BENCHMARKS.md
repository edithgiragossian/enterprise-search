
# Enterprise Search — Performance Benchmarks

## 1. Benchmark Overview

This document tracks the retrieval quality and search performance
of the Enterprise Search system throughout its development.

The objective is to evaluate and compare different retrieval
strategies using measurable information retrieval metrics.

## 2. Development Environment

| Component | Specification |
|---|---|
| Hardware | iMac 27-inch (2020) |
| Processor | Intel Core i7, 3.8 GHz, 8 cores |
| RAM | 32 GB |
| Operating System | macOS Sonoma 14.6.1 |
| Python | 3.12.10 |
| Execution Device | CPU |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Dimensions | 384 |
| Vector Database | Qdrant (local persistent mode) |
| Similarity Metric | Cosine similarity |
| Infrastructure | Local |
| Software and API Cost | $0.00 AUD |

## 3. Experiment 001 — Semantic Search Baseline

### Experiment Configuration

- Test date: 19 December 2026
- Retrieval strategy: Dense semantic vector search
- Documents indexed: 5
- Search queries: 5
- Top-K: 3
- Normalised embeddings: Enabled
- Query instruction: Enabled
- Reranking: Disabled
- Keyword search: Disabled
- Similarity threshold: None

### Objective

Evaluate whether semantic search can retrieve relevant enterprise
documents when user queries use different terminology from the
original document text.

### Test Queries

1. How many holidays do I get each year?
2. How can I recover my forgotten password?
3. What is the deadline for submitting reimbursement requests?
4. What training do new starters need to complete?
5. How do I make my account more secure when logging in?

### Retrieval Results

| Test | Topic | Expected Rank | Actual Rank | Similarity | Latency (ms) |
|---|---|---:|---:|---:|---:|
| 01 | Annual leave | 1 | 1 | 0.5822 | 801.31 |
| 02 | Password reset | 1 | 1 | 0.6006 | 557.68 |
| 03 | Expense claims | 1 | 1 | 0.6923 | 556.87 |
| 04 | Onboarding | 1 | 1 | 0.6910 | 553.58 |
| 05 | Authentication | 1 | 1 | 0.5904 | 555.53 |

### Retrieval Evaluation Metrics

| Metric | Result |
|---|---:|
| Successful test queries | 5/5 |
| Hit Rate@1 | 100% |
| Hit Rate@3 | 100% |
| Precision@1 | 100% |
| Precision@3 | 33.33% |
| Recall@3 | 100% |
| Mean Reciprocal Rank (MRR) | 1.000 |
| Mean Top-1 Similarity | 0.6313 |

Relevance evaluation assumes one relevant document per query.

### Latency Metrics

| Metric | Result |
|---|---:|
| Minimum latency | 553.58 ms |
| Maximum latency | 801.31 ms |
| Mean latency | 604.99 ms |
| Median latency (P50) | 556.87 ms |
| P95 latency | Not evaluated |
| P99 latency | Not evaluated |

Latency includes query embedding generation and vector retrieval.

Model loading, database connection setup, user input and result
printing are excluded from the measured latency.

Each query was executed in a separate application run.

### Engineering Observations

- All five queries retrieved the intended document at Rank 1.
- Semantic retrieval successfully matched different terminology.
- Irrelevant documents were returned at lower ranks.
- The authentication query had the smallest similarity score
  difference between the first and second results (0.0495).
- The first search was slower than subsequent searches.
- Further profiling is required to identify the cause of the
  first search's higher latency.

### Limitations

- The dataset contains only five fictional enterprise documents.
- The evaluation contains only five manually selected queries.
- Results do not establish production-level retrieval accuracy.
- Cosine similarity scores are not confidence probabilities.
- No automated relevance evaluation has been implemented.
- No concurrent load testing has been performed.
- The sample size is insufficient for reliable tail-latency
  benchmarking.
- Local Qdrant mode is not representative of a production
  vector database server under load.

## 4. Retrieval Strategy Comparison

| Strategy | Hit Rate@1 | Precision@3 | MRR | Mean Latency |
|---|---:|---:|---:|---:|
| Semantic search (initial baseline) | 100% | 33.33% | 1.000 | 604.99 ms |
| BM25 keyword search | Pending | Pending | Pending | Pending |
| Hybrid search (RRF) | Pending | Pending | Pending | Pending |
| Hybrid search + reranking | Pending | Pending | Pending | Pending |
| Optimised retrieval | Pending | Pending | Pending | Pending |

Future comparisons must use the same dataset, query set,
relevance labels and measurement methodology.

## 5. Future Benchmarking Roadmap

- [x] Establish initial semantic search baseline
- [ ] Integrate a larger enterprise dataset
- [ ] Evaluate document chunking strategies
- [ ] Implement BM25 keyword search
- [ ] Implement hybrid retrieval
- [ ] Evaluate cross-encoder reranking
- [ ] Build automated retrieval evaluation
- [ ] Evaluate RAG answer factuality
- [ ] Measure P50, P95 and P99 latency
- [ ] Perform concurrent load testing
- [ ] Profile and optimise retrieval performance
- [ ] Compare final results against a comparable baseline
