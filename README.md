# Enterprise Search & RAG System

A locally executed enterprise search and Retrieval-Augmented
Generation (RAG) engineering project built with Python,
open-source AI models and realistic enterprise datasets.

The project implements a complete document-processing and
advanced retrieval pipeline, together with a verified local
language model inference engine.

Retrieval and local generation are now connected through a validated
structured RAG integration, reusable orchestration and a development-only
evaluation pipeline with a reusable advisory citation audit. Exact source
excerpts are available for review; the frozen held-out evaluation and provisional assistant factuality
review are complete. Independent human adjudication remains pending. A local FastAPI service exposes search,
answer generation and advisory source excerpts. A Streamlit frontend
provides an interactive local interface for both search and generation,
with a privacy-preserving process-local monitoring dashboard.

## Portfolio overview

This is a **completed local engineering prototype**, not a production
enterprise service or a claim of production-grade answer accuracy.

- [System architecture](ARCHITECTURE.md): data/index flow, runtime
  boundaries, request lifecycle, configuration and trade-offs.
- [Portfolio case study and demo guide](PORTFOLIO.md): results,
  reproducible demonstration, resume bullets and interview preparation.
- [Final held-out evaluation](FINAL_EVALUATION_REPORT.md): frozen baseline,
  provisional semantic review and documented failure modes.

For the already prepared Intel macOS environment, launch the application:

    .venv/bin/python local_deploy.py launch

Open http://127.0.0.1:8501. For a fresh checkout, first follow the data,
model, index and environment preparation instructions below. A complete
fresh-clone deployment has not been validated.

## Project Highlights

| Engineering metric | Current result |
|---|---:|
| Enterprise documents profiled | 5,000 |
| Development corpus | 1,000 documents |
| Experimental chunking datasets | 14 |
| Experimental chunks validated | 187,513 |
| Indexed enterprise chunks | 11,999 |
| Embedding dimensions | 384 |
| Retrieval strategies | 4 |
| Locally executed AI models | 3 core + 1 experimental NLI |
| Automated regression tests passed | 510/510 |
| Local deployment preflight tests | 13/13 |
| Real local deployment verification | Passed |
| Monitoring backend and client tests passed | 19/19 |
| Real monitoring HTTP smoke test | Passed |
| Streamlit interaction tests passed | 9/9 |
| Real loopback HTTP and frontend server smoke | Passed |
| API contract and lifecycle tests passed | 18/18 |
| Real-model API smoke test | Passed |
| Evaluator and advisory audit unit tests passed | 37/37 |
| Baseline citation links audited | 111 |
| Exact baseline evidence spans extracted | 331 |
| Development retrieval hit rate (top 20 chunks, document-level) | 93.0% |
| Development baseline valid structured outputs | 41/43 |
| Eligible evaluation questions | 61 |
| Development evaluation questions | 43 |
| Held-out evaluation questions | 18 |
| Held-out document recall (top 20 distinct returned documents, macro) | 90.5% |
| Held-out valid structured outputs | 17/18 |
| Provisionally fully correct answers (all attempts) | 5/18 (27.8%) |
| Provisionally fully supported generated claims | 12/23 (52.2%) |
| Total distinct automated tests | 565/565 |
| Additional software/API expenditure | AUD $0.00 |

**Current milestone:** Completed local portfolio baseline — architecture and portfolio documentation (checkpoint 22).

**Future work:** Improve answer grounding on development data, independently adjudicate a new untouched evaluation set, benchmark load and validate fresh-clone deployment.

**Last updated:** 30 December 2026.

## 1. Project Objectives

- Build an end-to-end enterprise search and RAG system.
- Process realistic enterprise document collections.
- Implement reproducible document preparation pipelines.
- Compare multiple token-aware chunking strategies.
- Implement semantic, keyword and hybrid retrieval.
- Improve candidate ranking using a neural cross-encoder.
- Generate grounded answers using a local language model.
- Preserve source provenance and support citations.
- Evaluate retrieval quality and answer factuality.
- Measure and optimise system latency.
- Build a locally deployed search application.
- Avoid paid AI APIs and cloud infrastructure.

## 2. Current System Architecture

### 2.1 Offline Document Processing

    EnterpriseRAG-Bench
            |
            v
    Document Acquisition and Validation
            |
            v
    Dataset Profiling
            |
            v
    Deterministic Corpus Construction
            |
            v
    Document Normalisation
            |
            v
    Metadata Extraction
            |
            v
    Token-Aware Chunking
            |
            +-----------------------+
            |                       |
            v                       v
    BGE Embeddings            Lexical Tokenisation
            |                       |
            v                       v
    Qdrant Vector Index       SQLite BM25 Index

### 2.2 Online Retrieval

    User Search Query
            |
            +-----------------------+
            |                       |
            v                       v
    Semantic Retrieval        BM25 Retrieval
            |                       |
            +-----------+-----------+
                        |
                        v
            Weighted Reciprocal Rank Fusion
                        |
                        v
            Cross-Encoder Reranking
                        |
                        v
            Ranked Evidence and Source Metadata

The complete retrieval pipeline is implemented.

Semantic, BM25, hybrid and reranked retrieval can also
be executed independently.

### 2.3 Local Generation

    User Prompt and System Instructions
                    |
                    v
            Input Validation
                    |
                    v
            Qwen Prompt Formatting
                    |
                    v
            Context Budget Validation
                    |
                    v
            Local GGUF Inference
                    |
                    v
            Structured Generation Response

The local language model engine is implemented,
independently tested and benchmarked.

### 2.4 Current RAG Integration Architecture

    User Question
          |
          v
    Hybrid Retrieval
          |
          v
    Cross-Encoder Reranking
          |
          v
    Evidence Selection and Deduplication
          |
          v
    Token-Budget-Aware Context Construction
          |
          v
    Grammar-Constrained Local Language Model
      |
      v
    Structured Claim and Reference Validation
      |
      v
    Grounded Answer and Source Citations

The connection between retrieval and generation has been exercised
with real enterprise evidence. The reusable RAGEngine now owns both
retrieval and generation resources and returns structured responses with source provenance.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the final system and deployment diagrams, component contracts and limitations.

## 3. Technology Stack

| Technology | Version or specification | Purpose |
|---|---|---|
| Python | 3.12.10 | Core application development |
| PyTorch | 2.2.2 | Neural model execution |
| NumPy | 1.26.4 | Numerical operations |
| Sentence Transformers | 3.3.1 | Text embeddings |
| Transformers | 4.46.3 | Model and tokenizer integration |
| BGE | BAAI/bge-small-en-v1.5 | Semantic embeddings |
| Qdrant Client | 1.20.1 | Persistent vector storage |
| SQLite | Python standard library | Persistent keyword index |
| BM25 | Custom implementation | Lexical retrieval |
| Weighted RRF | Custom implementation | Hybrid ranking |
| MiniLM | cross-encoder/ms-marco-MiniLM-L6-v2 | Neural reranking |
| Qwen | Qwen2.5-1.5B-Instruct | Local answer generation |
| GGUF | Q4_K_M | Quantised model representation |
| llama-cpp-python | 0.3.16 | Local LLM inference |
| CMake | 3.31.6 | Native build tooling |
| Ninja | 1.11.1.4 | Native build automation |
| unittest | Python standard library | Automated testing |
| EnterpriseRAG-Bench | v1.0.0 | Enterprise dataset |
| Git and GitHub | Version control | Source code management |

FastAPI 0.141.1 and Uvicorn 0.52.1 provide the local application service.
Streamlit 1.66.1 provides the local frontend in a separate virtual
environment with its own frozen dependencies. The monitoring collector uses
the existing API and Python standard library, with no new dependencies.
Prepared local deployment is verified; production deployment hardening remains a subsequent milestone.

## 4. Enterprise Dataset Engineering

The project uses EnterpriseRAG-Bench, a benchmark dataset
containing simulated enterprise documents and associated
evaluation questions.

Official repository:

https://github.com/onyx-dot-app/EnterpriseRAG-Bench

### 4.1 Dataset Configuration

| Property | Value |
|---|---|
| Dataset version | v1.0.0 |
| Selected source | Confluence |
| Selected archive | confluence_slice_0001.zip |
| Available documents | 5,000 |
| Development documents | 1,000 |
| Original evaluation questions | 500 |
| Eligible evaluation questions | 61 |
| Sampling seed | 42 |
| File format | Plain text |
| Processing environment | Local CPU |

### 4.2 Dataset Profiling

| Metric | Result |
|---|---:|
| Documents analysed | 5,000 |
| Valid non-empty documents | 5,000 |
| UTF-8 encoding errors | 0 |
| Duplicate document IDs | 0 |
| Average characters per document | 9,829.17 |
| Average words per document | 1,288.25 |
| Average embedding tokens | 2,574.60 |
| Maximum embedding tokens | 8,030 |
| Embedding model token limit | 512 |
| Documents exceeding model limit | 4,913 |
| Percentage exceeding model limit | 98.26% |
| Profiling duration | 23.32 seconds |
| Profiling throughput | 214.41 documents/sec |

The profiling results establish an empirical requirement
for document chunking.

Embedding complete documents directly would risk
substantial information loss through truncation.

### 4.3 Document Formatting Analysis

| Formatting characteristic | Documents | Percentage |
|---|---:|---:|
| Markdown headings | 1,304 | 26.08% |
| Escaped newlines | 1,079 | 21.58% |
| Escaped quotation marks | 1,047 | 20.94% |

Formatting categories may overlap.

Escaped characters may represent legitimate technical
content rather than formatting errors.

### 4.4 Reproducible Corpus Construction

The development corpus contains:

- 128 required evidence documents.
- 872 additional deterministically sampled documents.
- 1,000 unique source documents.
- A reproducible dataset manifest.
- SHA-256 integrity fingerprints.

Original source documents remain unchanged.

The corpus is deliberately enriched with required
evaluation evidence and is not an unbiased random
sample of the complete benchmark.

## 5. Evaluation Dataset Preparation

### 5.1 Evidence Coverage

| Coverage category | Questions | Percentage |
|---|---:|---:|
| Fully covered | 61 | 12.20% |
| Partially covered | 53 | 10.60% |
| Uncovered | 356 | 71.20% |
| No expected document IDs | 30 | 6.00% |
| Total | 500 | 100.00% |

Only fully covered questions were selected for
the initial enterprise evaluation.

Evidence availability does not measure retrieval accuracy.

### 5.2 Development and Held-Out Split

| Metric | Development | Held-out test |
|---|---:|---:|
| Questions | 43 | 18 |
| Percentage | 70.49% | 29.51% |
| Unique evidence documents | 89 | 39 |

Validation confirmed:

- Zero overlapping question IDs.
- Zero overlapping expected evidence document IDs.
- Required evidence preservation.
- Reproducible evaluation splits.
- Reproducible dataset manifest generation.

Development questions will be used for configuration
selection and retrieval experiments.

Held-out questions are reserved for final evaluation.

Both sets use the same searchable document corpus.

Evaluation questions, gold answers and answer facts
must not be indexed as searchable documents.

The held-out set is small and excludes two eligible
question categories.

## 6. Document Normalisation

Two independently preserved normalisation versions
have been implemented.

### 6.1 Version 1

- UTF-8 document processing.
- Unicode byte order mark removal.
- Standardised line endings.
- Conservative boundary newline removal.
- Escaped character detection.
- Original content preservation.
- SHA-256 content fingerprints.

### 6.2 Version 2

- Heuristic escaped newline detection.
- Conservative decoding eligibility rules.
- Code fence safeguards.
- Double-backslash safeguards.
- Ambiguous content preservation.
- Transformation decision tracking.
- Versioned data lineage.

### 6.3 Normalisation Results

| Metric | Result |
|---|---:|
| Development documents | 1,000 |
| V1 modified documents | 468 |
| Documents containing escaped patterns | 253 |
| Initial V2 decoding candidates | 152 |
| Candidates excluded by safeguards | 44 |
| V2 modified documents | 108 |
| V2 preserved documents | 892 |
| Restored newlines | 15,077 |
| Additional paragraph segments | 2,979 |
| Independent validation errors | 0 |

Both versions were independently validated
and reproduced successfully.

Version 2 remains experimental.

Transformation consistency does not establish
semantic correctness or improved retrieval quality.

See [NORMALISATION_REPORT.md](NORMALISATION_REPORT.md).

## 7. Metadata Extraction

The metadata pipeline enriches both normalisation
versions using a consistent schema.

Implemented capabilities:

- Title extraction.
- Title date candidate detection.
- Twenty rule-based document classifications.
- Multi-label document type candidates.
- Code-aware section heading detection.
- Heading line positions.
- Token and word statistics.
- Source lineage preservation.
- Deterministic JSONL output.
- Cross-version integrity validation.

### Metadata Results

| Metric | V1 | V2 |
|---|---:|---:|
| Documents enriched | 1,000 | 1,000 |
| Heading coverage | 62.5% | 72.7% |
| Detected headings | 9,223 | 10,809 |
| Total embedding tokens | 2,460,327 | 2,428,294 |
| Processing time | 4.49 sec | 4.39 sec |
| Independent validation | Passed | Passed |
| Reproducibility | Passed | Passed |

Document type candidate coverage: 62.5%.

Documents exceeding the embedding model's
512-token limit: 96.1%.

Classification and heading detection remain heuristic.

See [METADATA_REPORT.md](METADATA_REPORT.md).

## 8. Advanced Document Chunking

Three token-aware chunking strategies are implemented:

1. Fixed-token chunking.
2. Recursive boundary-aware chunking.
3. Structure-aware chunking.

### 8.1 Experimental Configurations

| Configuration | Content-token budget | Overlap |
|---|---:|---:|
| A | 128 | 32 |
| B | 256 | 50 |
| C | 384 | 64 |
| D | 480 | 64 |

Not every configuration was executed for every strategy.

Recursive and structure-aware chunking use
adaptive overlap subject to the configured limit.

### 8.2 Experimental Results

| Strategy | Datasets | Chunks |
|---|---:|---:|
| Fixed-token | 8 | 103,713 |
| Recursive | 4 | 47,954 |
| Structure-aware | 2 | 35,846 |
| Total | 14 | 187,513 |

All experimental chunks passed automated
integrity validation.

Validation covers:

- Source document preservation.
- Chunk character offsets.
- Token limits.
- Chunk identifiers.
- Content fingerprints.
- Metadata consistency.
- Document coverage.
- Overlap constraints.

### 8.3 Selected Indexing Baseline

| Parameter | Value |
|---|---|
| Dataset | fixed_v2_B.jsonl |
| Normalisation version | V2 |
| Chunking strategy | Fixed-token |
| Content-token budget | 256 |
| Overlap | 50 |
| Documents | 1,000 |
| Chunks | 11,999 |
| Mean content tokens | 248.05 |
| Maximum model input tokens | 258 |

The selected configuration is an initial
engineering baseline, not a proven retrieval winner.

Formal retrieval evaluation will determine
the final chunking configuration.

See [CHUNKING_REPORT.md](CHUNKING_REPORT.md).

## 9. Enterprise Embedding and Vector Indexing

### 9.1 Embedding Configuration

| Parameter | Value |
|---|---|
| Model | BAAI/bge-small-en-v1.5 |
| Vector dimensions | 384 |
| Distance metric | Cosine similarity |
| Normalised embeddings | Enabled |
| Device | CPU |
| Model batch size | 8 |
| Database write batch size | 128 |
| Vector database | Qdrant local storage |
| Collection | enterprise_fixed_v2_b |

### 9.2 Implemented Capabilities

- Persistent vector indexing.
- Deterministic point identifiers.
- Source manifest validation.
- Embedding dimension validation.
- Finite-value and vector norm checks.
- Recoverable batch processing.
- Interrupted-run recovery.
- Idempotent indexing.
- Independent database validation.
- Semantic query embeddings.
- Metadata filtering.
- Structured JSON responses.

### 9.3 Embedding Results

| Metric | Result |
|---|---:|
| Indexed documents | 1,000 |
| Indexed chunks | 11,999 |
| Embedding duration | 454.74 sec |
| Database indexing duration | 10.48 sec |
| Combined pipeline duration | 465.23 sec |
| Overall throughput | 25.79 chunks/sec |
| Independent validation duration | 5.71 sec |
| Regenerated embedding samples | 32 |
| Automated semantic search tests | 20/20 |

All stored vectors and payloads passed independent
integrity validation.

A controlled interruption and recovery test
confirmed that completed batches were preserved.

See [EMBEDDING_REPORT.md](EMBEDDING_REPORT.md).

## 10. BM25 Keyword Retrieval

The project implements a persistent BM25 retrieval
engine using SQLite and Python.

### 10.1 Configuration

| Parameter | Value |
|---|---|
| Ranking algorithm | BM25 |
| k1 | 1.5 |
| b | 0.75 |
| Tokenisation | Technical lexical tokenisation |
| Storage | SQLite |
| Query execution | Read-only database access |

Technical tokenisation preserves compound identifiers
and indexes their component terms.

The implementation supports exact terminology,
technical identifiers and metadata filtering.

### 10.2 Indexing Results

| Metric | Result |
|---|---:|
| Documents | 1,000 |
| Indexed chunks | 11,999 |
| Lexical tokens | 1,742,266 |
| Vocabulary | 60,985 |
| Postings | 1,323,106 |
| Index build duration | 24.64 sec |
| Index size | 264.43 MiB |
| Independent validation | Passed |
| Automated tests | 45/45 |

The index was independently reconstructed and validated.

BM25 relevance parameters remain provisional.

See [BM25_REPORT.md](BM25_REPORT.md).

## 11. Hybrid Retrieval

Semantic and BM25 retrieval are combined using
configurable weighted Reciprocal Rank Fusion.

### 11.1 Fusion Method

For a candidate appearing in one or more rankings:

    RRF score = sum(weight / (k + rank))

Candidates absent from a retrieval ranking
receive no contribution from that ranking.

### 11.2 Baseline Configuration

| Parameter | Value |
|---|---:|
| Semantic candidate depth | 20 |
| BM25 candidate depth | 20 |
| RRF smoothing constant | 60 |
| Semantic weight | 1.0 |
| BM25 weight | 1.0 |
| Default returned results | 5 |

### 11.3 Implemented Capabilities

- Independent retrieval candidate depths.
- Configurable fusion weights.
- Chunk-level deduplication.
- Deterministic ranking.
- Original score preservation.
- Candidate overlap statistics.
- Metadata filtering.
- Source provenance.
- Explicit failure propagation.
- Component latency instrumentation.
- Structured JSON responses.

All 51 automated hybrid retrieval tests passed.

The combined semantic, BM25 and hybrid
regression suite passed 116 tests.

See [HYBRID_REPORT.md](HYBRID_REPORT.md).

## 12. Cross-Encoder Reranking

A second-stage neural reranker evaluates
query-passage relevance after hybrid retrieval.

### 12.1 Model Configuration

| Parameter | Value |
|---|---|
| Model | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Parameters | Approximately 22.7 million |
| Licence | Apache 2.0 |
| Device | CPU |
| Maximum sequence length | 512 |
| Reranking candidate depth | 20 |
| Inference batch size | 1 |
| Default final results | 5 |
| Relevance threshold | Disabled by default |

### 12.2 Implemented Capabilities

- Pinned model revision.
- SHA-256 model weight verification.
- Local-only model loading.
- Query-passage token budgeting.
- Cross-encoder relevance scoring.
- Optional relevance threshold.
- Deterministic tie-breaking.
- Original RRF score preservation.
- Ranking change statistics.
- Source metadata preservation.
- Component-level latency measurement.

All 43 automated reranking tests passed.

The combined retrieval regression suite
passed 159 tests.

Cross-encoder scores are raw relevance logits,
not calibrated probabilities.

See [RERANKING_REPORT.md](RERANKING_REPORT.md).

## 13. Retrieval Performance Benchmarks

### 13.1 Integrated Retrieval Comparison

Benchmark environment:

- Intel iMac with 32 GB RAM.
- Local CPU inference.
- 1,000 enterprise documents.
- 11,999 indexed chunks.
- 10 exploratory search queries.
- 10 repetitions per query.
- 400 measured searches.
- 20 warmup searches.

| Strategy | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| Semantic | 26.01 | 24.95 | 30.54 | 31.86 |
| BM25 | 68.92 | 69.15 | 144.50 | 205.07 |
| Hybrid | 113.92 | 110.59 | 241.53 | 284.44 |
| Reranked | 496.72 | 485.04 | 620.61 | 689.98 |

All four strategies demonstrated stable rankings
across repeated benchmark queries.

### 13.2 Engineering Findings

- Semantic retrieval had the lowest mean latency.
- BM25 scoring was a major hybrid retrieval cost.
- Reciprocal Rank Fusion introduced minimal overhead.
- Cross-encoder inference dominated reranking latency.
- Reranking changed the top-ranked chunk in 90%
  of paired benchmark comparisons.
- Reranking introduced an average of 3.2 new
  chunks into the top five results.

Ranking changes do not establish improved relevance.

The benchmarks measure exploratory sequential
performance rather than labelled retrieval accuracy
or concurrent production capacity.

P95 and P99 estimates remain exploratory.

### 13.3 Initial Foundational Experiment

The original five-document prototype remains
available as a foundational search experiment.

| Metric | Result |
|---|---:|
| Documents | 5 |
| Manual evaluation queries | 5 |
| Hit Rate@1 | 100% |
| Hit Rate@3 | 100% |
| Precision@1 | 100% |
| Precision@3 | 33.33% |
| Recall@3 | 100% |
| Mean Reciprocal Rank | 1.000 |
| Mean latency | 604.99 ms |

These results apply only to the small original
prototype and must not be generalised to
the enterprise development corpus.

See [BENCHMARKS.md](BENCHMARKS.md).

## 14. Local Language Model Integration

A reusable local inference engine has been implemented
using a quantised Qwen instruction model.

### 14.1 Model Configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Architecture | Qwen2 |
| Licence | Apache 2.0 |
| Quantisation | Q4_K_M |
| Model format | GGUF v3 |
| Runtime-reported parameters | Approximately 1.78 billion |
| Runtime | llama-cpp-python 0.3.16 |
| Model file size | Approximately 1.04 GiB |
| Native context window | 32768 tokens |
| Configured context window | 4096 tokens |
| CPU threads | 8 |
| Batch size | 256 |
| GPU layer offloading | Disabled |
| KV-cache offloading | Disabled |
| Default maximum generated tokens | 256 |
| Temperature | 0.0 |
| Random seed | 42 |

The model is marketed as part of the 1.5B family.
The runtime reports approximately 1.78 billion parameters.

### 14.2 Model Integrity

Official model repository:

https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF

Pinned revision:

    a615a81362316d7b9f5a7a9c4313adfdf9b54588

Expected SHA-256:

    6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e

Expected local model path:

    models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf

Model weights are excluded from Git.

### 14.3 Implemented Capabilities

- Reusable LocalLLMEngine class.
- Immutable generation configuration.
- GGUF header and checksum verification.
- Runtime version validation.
- Explicit Qwen prompt formatting.
- Reserved control-marker rejection.
- Accurate formatted prompt token counting.
- Context-window budget validation.
- Oversized request rejection.
- Configurable generation parameters.
- Structured response validation.
- Optional grammar-constrained JSON schema generation.
- Independent structured output validation.
- Token accounting.
- Generation latency instrumentation.
- Effective completion throughput measurement.
- Peak process memory measurement.
- Thread-safe serialised model access.
- Context-managed resource cleanup.
- Offline inference after model acquisition.

### 14.4 Context Budget Management

    Required tokens = Prompt tokens + Reserved completion tokens

Requests exceeding the configured context window
are rejected before generation.

A controlled test requiring 552 tokens in a
512-token context window was correctly rejected.

The engine does not silently truncate supplied evidence.

Reserved-marker rejection is not a complete
prompt-injection defence.

## 15. Local LLM Performance

### 15.1 Benchmark Methodology

- Four synthetic enterprise context workloads.
- Ten measured repetitions per workload.
- Four warmup requests.
- Forty measured generation requests.
- Shared local model instance.
- Seeded workload execution order.
- Maximum generated tokens: 128.
- Temperature: 0.0.
- CPU threads: 8.
- Configured context window: 4096.

### 15.2 Latency Results

| Workload | Prompt tokens | Mean ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| Short | 118 | 1244.55 | 1270.21 | 1284.28 |
| Medium | 509 | 2876.78 | 2985.71 | 3018.87 |
| Long | 1024 | 4763.12 | 4924.29 | 4953.63 |
| Extended | 2041 | 9552.04 | 9986.25 | 10028.30 |

### 15.3 Effective Generation Throughput

| Workload | Output tokens | Effective tokens/sec |
|---|---:|---:|
| Short | 23 | 18.50 |
| Medium | 28 | 9.75 |
| Long | 22 | 4.63 |
| Extended | 27 | 2.83 |

Effective throughput includes prompt processing
and generation overhead.

It is not isolated decoding throughput.

### 15.4 Reliability and Resource Consumption

| Metric | Result |
|---|---:|
| Measured requests completed | 40/40 |
| Controlled expected-answer matches | 40/40 |
| Expected-answer match rate | 100% |
| Workloads with exact answer repeatability | 4/4 |
| Natural completions | 40/40 |
| Generation limits reached | 0 |
| Peak process memory | 1.89 GiB |
| Engine initialisation | 2771.87 ms |
| Model loading | 859.92 ms |
| Total benchmark duration | 209.20 sec |
| Model checksum unchanged | Yes |

The expected-answer match rate is based on
lexical matching of controlled policy values.

It does not establish general enterprise
question-answering accuracy or factuality.

Memory measurements represent cumulative
process resident-memory peaks.

Retrieval and reranking models were not
simultaneously loaded during this benchmark.

### 15.5 Engineering Implications

The extended workload was approximately
7.67 times slower than the short workload.

Prompt length and output length both vary
between benchmark workloads.

The results support investigating explicit
context budgets and evidence selection
during subsequent RAG integration.

Initial RAG integration settings:

| Parameter | Provisional value |
|---|---|
| Semantic retrieval depth | 20 |
| BM25 retrieval depth | 20 |
| Reranking candidate depth | 20 |
| Evidence chunks for consideration | 5 |
| Target total input prompt | 1024-1536 tokens |
| Maximum generated tokens (structured RAG experiment) | 256 |
| Context window | 4096 |

These settings require formal evaluation
before final configuration selection.

See [LOCAL_LLM_REPORT.md](LOCAL_LLM_REPORT.md).

### 15.6 Structured RAG Integration (Step 25.5)

The RAG context builder validates ranked evidence, removes duplicate and
contained passages, accounts for overlaps and backfills rejected candidates.
Exact local-model token counts enforce a 1,536-token prompt limit and a
4,096-token runtime context window. Up to five passages are selected.

The structured generation experiment reserves 256 completion tokens.
The response schema contains claims with evidence references and an
insufficient-evidence flag. References are restricted to selected labels;
validated references are formatted as citations by the application.
Schema compliance does not establish semantic support.

| Diagnostic experiment | Selected passages | RAG processing latency | Citation support |
|---|---:|---:|---:|
| Broad deployment question | 4 | 7.22 s | Observed claim supported; incomplete answer |
| Targeted rollback question | 5 | 8.73 s | 0/3 references supported |
| Targeted rollback, isolated evidence | 1 | 3.80 s | 1/1 reference supported |

The isolated experiment reduced observed processing latency by about 56.4%.
Both rollback answers omitted the contractual exception to the 30-day
minimum. Multiple-passage retrieval remains the default to preserve
multi-document reasoning capability. These individual experiments exclude
retrieval and model initialisation from RAG processing latency and are not
representative accuracy or tail-latency benchmarks.

See [RAG_REPORT.md](RAG_REPORT.md) for detailed results and limitations.

### 15.7 Development RAG Evaluation (Step 25.7)

The 43-question development run achieved 93.0% document hit rate and
86.9% document recall within the top 20 reranked chunks. All 38 context
configurations completed. The baseline produced 41/43 valid structured
responses; a wider prompt achieved 42/43 but weakened expected-document
citation overlap. The original defaults remain unchanged. The 18 held-out
questions were not accessed. These are not factuality measurements.

See [DEVELOPMENT_RAG_REPORT.md](DEVELOPMENT_RAG_REPORT.md) for the
full experimental comparison, failure analysis and reproduction commands.

### 15.8 Advisory Citation Audit (Step 26)

All 111 baseline citation links were audited, producing 331 exact
offset-checked evidence spans. Short-span NLI recovered six of eight
provisionally supported examples at a 0.50 diagnostic threshold, but
incorrectly supported one of four synthetic contradictions. No automatic
verification gate or answer rejection was enabled. The original RAG
defaults remain unchanged. See [CITATION_AUDIT_REPORT.md](CITATION_AUDIT_REPORT.md).

### 15.9 Frozen Held-Out Assessment

All 18 reserved questions were attempted once using the frozen development
baseline; 18 retrieval operations succeeded and 17 structured outputs
were valid. Top-20 distinct-document macro recall was 90.5% and hit rate
94.4%. Provisional assistant rubric review judged 5/18 answers fully
correct, 7 partially correct, 2 incorrect, 3 effective abstentions and
1 generation error. Of 23 generated claim objects, 12 were fully
supported, 3 partially supported and 8 unsupported by their actual
citations. Correctness and citation support are separate measures.
Median all-attempt end-to-end latency was 11.98 seconds on the tested
Intel iMac. This is a small sequential sample, not a load benchmark.

These are honest baseline results, not a claim of production accuracy
or independently adjudicated factuality. No held-out tuning was performed.
See [FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md).

## 16. Automated Testing and Validation

### 16.1 Regression Test Results

| Component | Passed tests |
|---|---:|
| Semantic retrieval | 20/20 |
| BM25 retrieval | 45/45 |
| Hybrid retrieval | 51/51 |
| Cross-encoder reranking | 43/43 |
| Local LLM inference | 110/110 |
| RAG engine | 144/144 |
| RAG orchestration | 32/32 |
| FastAPI contract and lifecycle | 18/18 |
| Frontend HTTP client | 15/15 |
| Service monitoring | 15/15 |
| Monitoring client | 4/4 |
| Local deployment preflight | 13/13 |
| Total | 510/510 |

The checkpoint-21 combined regression run passed 510 tests without
failures or errors. Separately, 46 evaluator and advisory audit unit tests
and nine Streamlit interaction tests passed (565 distinct automated tests).
The real-model API and real loopback HTTP smoke tests passed separately.
Checkpoint preparation reruns the full suite and the evaluator tests.
Passing tests does not establish factual answer accuracy.

### 16.2 Additional Validation

- Dataset file integrity.
- Deterministic corpus construction.
- Evidence-aware evaluation splitting.
- Normalisation reproducibility.
- Independent metadata validation.
- Chunk-level integrity validation.
- Embedding database validation.
- Controlled embedding recovery.
- BM25 index reconstruction.
- Reranker model integrity.
- Local LLM model integrity.
- Benchmark artifact integrity.
- Dependency health verification.

These validation procedures are additional
to the twelve counted regression suites.

Test counts are not a measurement of
source-code coverage percentage.

Development diagnostics and the frozen held-out evaluation are complete.
Provisional assistant semantic review is documented; independent human
adjudication and larger-scale validation remain future work.

## 17. Project Structure

    enterprise-search/
    |
    |-- ingest_test.py
    |-- search_test.py
    |
    |-- profile_dataset.py
    |-- build_dataset.py
    |-- split_evaluation.py
    |
    |-- normalise_documents.py
    |-- normalise_documents_v2.py
    |-- extract_metadata.py
    |
    |-- chunk_documents.py
    |-- recursive_chunk_documents.py
    |-- structure_chunk_documents.py
    |-- validate_chunks.py
    |
    |-- embed_documents.py
    |-- validate_embeddings.py
    |-- test_embedding_recovery.py
    |
    |-- semantic_search.py
    |-- test_semantic_search.py
    |
    |-- keyword_search.py
    |-- validate_keyword_index.py
    |-- test_keyword_search.py
    |
    |-- hybrid_search.py
    |-- test_hybrid_search.py
    |-- benchmark_hybrid_search.py
    |
    |-- verify_reranker.py
    |-- reranker.py
    |-- test_reranker.py
    |-- benchmark_reranker.py
    |-- benchmark_reranked_search.py
    |
    |-- verify_llm.py
    |-- local_llm.py
    |-- test_local_llm.py
    |-- benchmark_local_llm.py
    |
    |-- rag_engine.py
    |-- test_rag_engine.py
    |-- test_rag_orchestration.py
    |-- evaluate_rag_development.py
    |-- evaluate_final_rag.py
    |-- compare_rag_development.py
    |-- verify_rag_citations.py
    |-- evaluate_nli_citations.py
    |-- citation_audit.py
    |-- enterprise_api.py
    |-- test_enterprise_api.py
    |-- smoke_enterprise_api.py
    |-- frontend_app.py
    |-- frontend_client.py
    |-- test_frontend_client.py
    |-- frontend_ui_tests.py
    |-- run_enterprise_app.py
    |-- service_monitor.py
    |-- test_service_monitor.py
    |-- local_deploy.py
    |-- test_local_deploy.py
    |-- start_enterprise.command
    |-- test_monitoring_client.py
    |-- monitoring_ui_tests.py
    |-- .streamlit/config.toml
    |
    |-- README.md
    |-- requirements.txt
    |-- requirements-ui.txt
    |-- .gitignore
    |
    |-- BENCHMARKS.md
    |-- DATASET_PROFILE.md
    |-- NORMALISATION_REPORT.md
    |-- METADATA_REPORT.md
    |-- CHUNKING_REPORT.md
    |-- EMBEDDING_REPORT.md
    |-- BM25_REPORT.md
    |-- HYBRID_REPORT.md
    |-- RERANKING_REPORT.md
    |-- LOCAL_LLM_REPORT.md
    |-- RAG_REPORT.md
    |-- DEVELOPMENT_RAG_REPORT.md
    |-- CITATION_AUDIT_REPORT.md
    |-- API_REPORT.md
    |-- FRONTEND_REPORT.md
    |-- MONITORING_REPORT.md
    |-- DEPLOYMENT_REPORT.md
    |-- FINAL_EVALUATION_REPORT.md
    |-- ARCHITECTURE.md
    |-- PORTFOLIO.md
    |
    |-- data/
    |   |-- raw/
    |   |-- processed/
    |   |   |-- chunks/
    |   |-- evaluation/
    |   |-- environment/
    |
    |-- models/
    |   |-- qwen/
    |
    |-- qdrant_storage/
    |-- .venv/

The data, models, vector database and virtual
environment directories are local generated
or downloaded resources excluded from Git.

## 18. Installation and Reproduction

### 18.1 Environment Requirements

The tested environment is:

- Intel macOS.
- Python 3.12.10.
- Apple Command Line Tools.
- Compatible native C/C++ build tooling.
- Sufficient local disk space.
- Locally cached model artifacts.

The pinned dependencies reflect the tested
Intel macOS environment.

Compatibility with other platforms and Python
versions has not been established.

### 18.2 Clone the Repository

    git clone https://github.com/edithgiragossian/enterprise-search.git

    cd enterprise-search

### 18.3 Create a Python Virtual Environment

For a new installation:

    python3 -m venv .venv

    source .venv/bin/activate

For an existing installation, activate
the existing virtual environment.

### 18.4 Dependencies

The project dependency snapshot is stored in:

    requirements.txt

The local LLM runtime requires a compatible
native build or platform-specific wheel.

The tested Intel macOS build procedure
is documented in LOCAL_LLM_REPORT.md.

Review that procedure before installing
the complete dependency snapshot.

After environment installation, verify
declared dependency compatibility:

    python -m pip check

A successful dependency check does not
constitute a security vulnerability assessment.

### 18.5 Dataset Preparation

Download the required Confluence archive
and evaluation questions from the official
EnterpriseRAG-Bench repository.

Expected source paths:

    data/raw/confluence/
    data/evaluation/questions.jsonl

Create the required local directories:

    mkdir -p data/raw data/processed data/evaluation

Execute the preparation pipeline:

    python profile_dataset.py

    python build_dataset.py

    python split_evaluation.py

    python normalise_documents.py

    python normalise_documents_v2.py

    python extract_metadata.py

See DATASET_PROFILE.md for archive
fingerprints and detailed preparation requirements.

### 18.6 Chunking

Generate the selected indexing baseline:

    python chunk_documents.py --version v2 --config B

Generate alternative chunking experiments:

    python recursive_chunk_documents.py --version v2 --config B

    python structure_chunk_documents.py --version v2 --config B

The complete chunk validation script expects
all 14 experimental datasets to exist.

See CHUNKING_REPORT.md for the full
experiment reproduction sequence.

### 18.7 Embedding and Indexing

The embedding model must be available
in the local Hugging Face model cache.

Generate the enterprise vector index:

    python embed_documents.py

Validate stored vectors and payloads:

    python validate_embeddings.py

Build the BM25 index:

    python keyword_search.py --build

Validate the keyword index:

    python validate_keyword_index.py

The current indexing implementation expects
the pinned development dataset and chunk fingerprints.

### 18.8 Reranker Preparation

Acquire and verify the pinned reranker:

    python verify_reranker.py

This step may download the required model
artifacts if they are not already cached.

Subsequent reranking uses local-only model loading.

### 18.9 Local LLM Preparation

Download the pinned GGUF model from the
official model repository.

Place it at:

    models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf

Verify the downloaded model:

    shasum -a 256 models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf

Compare the result against the expected
SHA-256 recorded in Section 14.

Run model and runtime verification:

    python verify_llm.py

Detailed native runtime build instructions
are available in LOCAL_LLM_REPORT.md.

## 19. Running the Current System

Execute commands from the project root
with the virtual environment activated.

### 19.1 Semantic Search

    python semantic_search.py --query "model deployment requirements" --top-k 5

### 19.2 Keyword Search

    python keyword_search.py --query "rollback" --top-k 5

### 19.3 Hybrid Search

    python hybrid_search.py --query "model deployment requirements" --top-k 5

### 19.4 Reranked Search

    python reranker.py --query "rollback" --top-k 5

### 19.5 Structured JSON Output

    python reranker.py --query "rollback" --top-k 5 --json

### 19.6 Metadata Filtering

    python reranker.py --query "model deployment requirements" --document-type prd

### 19.7 Local Language Model

    python local_llm.py --prompt "Explain enterprise search." --max-new-tokens 128

### 19.8 Local Generation with JSON Response Metadata

    python local_llm.py --prompt "Explain enterprise search." --max-new-tokens 128 --json

### 19.9 Original Search Prototype

    python ingest_test.py

    python search_test.py

The original prototype uses a separate
five-document collection.

The independent commands remain available. The following integration
example connects retrieval to structured generation.

### 19.10 Structured RAG integration example

```python
import json
from reranker import RerankedSearchEngine
from local_llm import LocalLLMEngine
from rag_engine import generate_structured_answer

question = "What are the model deployment requirements?"
with RerankedSearchEngine() as retriever:
    retrieval = retriever.search(question, top_k=20)
with LocalLLMEngine() as llm:
    result = generate_structured_answer(question, retrieval["results"], llm)
print(json.dumps(result, indent=2, ensure_ascii=False))
```

This is a component-level integration example, not a production API.

For reusable orchestration:

```python
from rag_engine import RAGEngine

with RAGEngine() as engine:
    result = engine.answer("What are the model deployment requirements?")
    print(result["answer"])
```

### Local FastAPI service

    python -m uvicorn enterprise_api:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log

Open http://127.0.0.1:8000/docs for the interactive API schema.
Endpoints: GET /health, GET /metrics, POST /v1/search and POST /v1/answer.
Run one worker and bind only to loopback: authentication and production
network security are not implemented. The API reuses the original RAG
configuration and returns advisory exact-source excerpts, not verified facts.
See [API_REPORT.md](API_REPORT.md).

### Local Streamlit application

From the project root with the original .venv activated, create the separate
frontend environment on a fresh installation:

    python -m venv data/environment/streamlit_venv
    data/environment/streamlit_venv/bin/python -m pip install --only-binary=:all: -r requirements-ui.txt

Launch both servers (stop any existing API server first):

    python run_enterprise_app.py

Open http://127.0.0.1:8501. The launcher starts one backend on port 8000
and Streamlit on port 8501, both on loopback. Press Control-C in the
launcher Terminal to stop both. Append --verify for the development-only
real HTTP smoke test, or --verify-only to test and stop both services.
Select System monitoring in the sidebar for request outcomes, bounded
latency percentiles, engine health and peak backend memory.
See [FRONTEND_REPORT.md](FRONTEND_REPORT.md) and
[MONITORING_REPORT.md](MONITORING_REPORT.md).

### Prepared local deployment

On Intel macOS with the project environments, indexes and models prepared,
double-click the executable start_enterprise.command in Finder or run:

    .venv/bin/python local_deploy.py launch

No manual environment activation is needed for this launcher. Available commands:

    .venv/bin/python local_deploy.py doctor
    .venv/bin/python local_deploy.py status
    .venv/bin/python local_deploy.py verify

Doctor checks both dependency locks, pinned model checksum and loopback
configuration without installing packages. Verify additionally starts, tests
and stops both real local servers. The launcher refuses occupied ports.
See [DEPLOYMENT_REPORT.md](DEPLOYMENT_REPORT.md) for scope, recovery and limitations.

## 20. Running Automated Tests

### Semantic Retrieval

    python -m unittest discover -s . -p "test_semantic_search.py" -v

### BM25 Retrieval

    python -m unittest discover -s . -p "test_keyword_search.py" -v

### Hybrid Retrieval

    python -m unittest discover -s . -p "test_hybrid_search.py" -v

### Cross-Encoder Reranking

    python -m unittest discover -s . -p "test_reranker.py" -v

### Local Language Model

    python -m unittest discover -s . -p "test_local_llm.py" -v

### RAG Engine

    python -m unittest discover -s . -p "test_rag_engine.py" -v

### RAG Orchestration

    python -m unittest discover -s . -p "test_rag_orchestration.py" -v

### Development Evaluators

    python evaluate_rag_development.py --self-test
    python compare_rag_development.py --self-test
    python verify_rag_citations.py --self-test
    python evaluate_nli_citations.py --self-test
    python citation_audit.py --self-test

### Local API

    python -m unittest test_enterprise_api -v
    python smoke_enterprise_api.py

### Frontend

    python -m unittest test_frontend_client -v
    data/environment/streamlit_venv/bin/python -m unittest frontend_ui_tests -v

### Monitoring

    python -m unittest test_service_monitor test_monitoring_client -v
    data/environment/streamlit_venv/bin/python -m unittest monitoring_ui_tests -v
    python run_enterprise_app.py --verify-only

### Deployment preflight

    python -m unittest test_local_deploy -v
    python local_deploy.py verify

### Combined Regression

    python -m unittest discover -s . -p "test_*.py" -v

### Dependency Health

    python -m pip check

Some integration tests require the actual
local models and prepared enterprise indexes.

The test suites should be executed sequentially
in the tested local storage configuration.

## 21. Running Performance Benchmarks

### Hybrid Retrieval

    python -u benchmark_hybrid_search.py --repetitions 10 --warmup 5

### Reranker CPU Configuration

    python benchmark_reranker.py

### Integrated Retrieval Comparison

    python benchmark_reranked_search.py --repetitions 10 --warmup 5

### Local LLM Performance

    python benchmark_local_llm.py

Generated benchmark reports are stored
under data/evaluation/.

The technical reports document benchmark
configurations, measured results and
artifact fingerprints.

Latency and memory measurements may vary
between hardware configurations and executions.

## 22. Engineering Design Principles

### Reproducibility

- Deterministic sampling.
- Pinned model revisions where implemented.
- Versioned preprocessing outputs.
- Explicit experimental configurations.
- Recorded dependency versions.
- SHA-256 integrity verification.
- Seeded benchmark execution.

### Reliability

- Defensive input validation.
- Independent artifact validation.
- Recoverable embedding batches.
- Deterministic identifiers.
- Explicit error propagation.
- Resource cleanup.
- Automated regression testing.

### Performance

- Token-aware document processing.
- CPU batch-size benchmarking.
- Persistent search indexes.
- Configurable retrieval candidate depths.
- Component-level latency instrumentation.
- Context-window budget management.

### Data Lineage

- Original source document preservation.
- Document identifiers.
- Chunk identifiers.
- Character offsets.
- Content fingerprints.
- Metadata preservation.
- Retrieval score provenance.

## 23. Security and Privacy

The project uses local inference and retrieval
rather than external paid AI APIs.

Implemented safeguards include:

- Model file integrity verification.
- Local-only model loading during retrieval.
- Parameterised SQLite queries.
- Read-only keyword search connections.
- Input validation.
- Context-window protection.
- Reserved model control-marker rejection.
- Explicit resource management.
- Git exclusions for local model weights.
- Git exclusions for generated datasets and indexes.

The repository does not require external
language model API credentials.

Future security work includes:

- Enterprise authentication.
- Document-level authorisation.
- Multi-user isolation.
- Comprehensive prompt-injection mitigation.
- Sensitive information detection.
- Security audit logging.
- Dependency vulnerability assessment.

Local execution does not independently
establish enterprise security or compliance.

## 24. Technical Documentation

| Report | Description |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | Foundational retrieval experiments |
| [DATASET_PROFILE.md](DATASET_PROFILE.md) | Dataset profiling, sampling and evaluation preparation |
| [NORMALISATION_REPORT.md](NORMALISATION_REPORT.md) | Text transformations, safeguards and validation |
| [METADATA_REPORT.md](METADATA_REPORT.md) | Metadata extraction and classification |
| [CHUNKING_REPORT.md](CHUNKING_REPORT.md) | Chunking experiments and integrity validation |
| [EMBEDDING_REPORT.md](EMBEDDING_REPORT.md) | Recoverable embedding and vector indexing |
| [BM25_REPORT.md](BM25_REPORT.md) | Persistent lexical retrieval |
| [HYBRID_REPORT.md](HYBRID_REPORT.md) | Weighted RRF and comparative benchmarking |
| [RERANKING_REPORT.md](RERANKING_REPORT.md) | Neural reranking and performance analysis |
| [LOCAL_LLM_REPORT.md](LOCAL_LLM_REPORT.md) | Local inference, testing and generation benchmarks |
| [RAG_REPORT.md](RAG_REPORT.md) | Structured RAG integration, experiments and limitations |
| [DEVELOPMENT_RAG_REPORT.md](DEVELOPMENT_RAG_REPORT.md) | Development evaluation, controlled comparison and limitations |
| [CITATION_AUDIT_REPORT.md](CITATION_AUDIT_REPORT.md) | Exact evidence spans, NLI experiments and advisory limits |
| [API_REPORT.md](API_REPORT.md) | Local service routes, resource lifecycle, API tests and limitations |
| [FRONTEND_REPORT.md](FRONTEND_REPORT.md) | Streamlit application, isolated environment, client/UI and network smoke tests |
| [MONITORING_REPORT.md](MONITORING_REPORT.md) | Request accounting, privacy boundaries, latency windows and local monitoring smoke |
| [DEPLOYMENT_REPORT.md](DEPLOYMENT_REPORT.md) | Reproducible preflight, local launcher, real deployment verification and operational boundaries |
| [FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md) | Frozen held-out metrics, provisional review, latency and limitations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Final architecture, request flow, resource lifecycle and deployment boundaries |
| [PORTFOLIO.md](PORTFOLIO.md) | Portfolio case study, demo walkthrough, resume bullets and interview preparation |

The technical reports preserve detailed
methodology, experimental measurements,
reproduction instructions and limitations.

## 25. Development Environment

| Component | Specification |
|---|---|
| Computer | Apple iMac 27-inch, 2020 |
| Operating system | macOS Sonoma 14.6.1 |
| Architecture | x86_64 |
| Processor | Intel Core i7-10700K |
| CPU frequency | 3.8 GHz |
| Physical CPU cores | 8 |
| Logical CPU cores | 16 |
| RAM | 32 GiB |
| GPU | AMD Radeon Pro 5500 XT |
| GPU memory | 8 GB |
| Python | 3.12.10 |
| Model execution | Local CPU |
| Vector storage | Qdrant local mode |
| Keyword storage | SQLite |

GPU acceleration has not been benchmarked.

The compiled local LLM runtime includes
Metal support despite the requested
Metal-disabled build configuration.

GPU layer and KV-cache offloading are
explicitly disabled in the tested baseline.

The exact native build discrepancy is
documented in LOCAL_LLM_REPORT.md.

## 26. Current Limitations

### Dataset and Preprocessing

- Only the first Confluence slice is included.
- The development corpus contains 1,000 documents.
- Required evaluation evidence is deliberately preserved.
- The corpus is not representative of the full benchmark.
- Only 61 evaluation questions are eligible.
- The held-out set contains only 18 questions.
- Two eligible question categories are absent from the held-out set.
- Duplicate document content has not been investigated.
- Normalisation V2 remains experimental.
- Metadata extraction relies on heuristics.
- The optimal chunking strategy is not yet established.

### Retrieval

- Labelled retrieval quality was measured on limited benchmark subsets; general enterprise retrieval accuracy is not established.
- BM25 parameters and RRF weights remain provisional.
- Reranker relevance thresholds are not calibrated.
- Semantic retrieval may return irrelevant nearest neighbours.
- Ranking changes do not prove improved relevance.
- Qdrant local mode is not a production vector database server.
- Concurrent retrieval throughput is not established.

### Local Generation

- The language model is relatively small.
- Complex enterprise reasoning remains unverified.
- Controlled benchmarks use synthetic evidence.
- Lexical answer matching does not establish factuality.
- Only four independent generation workloads were tested.
- The full native context window has not been evaluated.
- GPU acceleration remains untested.
- Native build reproducibility is not fully established.
- Reserved-marker validation does not prevent all prompt injection.

### Evaluation and Deployment

- Reusable RAG orchestration is implemented; semantic answer verification remains incomplete.
- Citation label validation and exact advisory evidence excerpts are implemented; reliable semantic verification remains unestablished.
- Answer completeness and preservation of contractual qualifications remain unresolved.
- Competing evidence may impair citation attribution.
- A provisional assistant factuality review is complete; independent human adjudication and larger-scale evaluation remain future work.
- Benchmark tail-latency estimates are exploratory.
- Production-level concurrent load testing is incomplete.
- Combined retrieval and generation memory has not been systematically benchmarked.
- Source-code coverage percentage is not measured.
- The loopback API, Streamlit frontend, monitoring and prepared local deployment are verified. Fresh-clone and public/production deployment remain unvalidated.
- Monitoring counters reset on restart and are not a distributed metrics service; small latency samples are exploratory.
- API concurrency is deliberately restricted to one active inference; authentication and access control are not implemented.

Results are not directly comparable with the
full EnterpriseRAG-Bench leaderboard.

## 27. Development Roadmap

### Phase 1 — Foundation

Status: Completed.

- [x] Development environment setup
- [x] Embedding model integration
- [x] Vector database configuration
- [x] Basic document ingestion
- [x] Semantic document retrieval
- [x] Initial retrieval testing
- [x] Initial latency measurement
- [x] Baseline benchmark documentation

### Phase 2 — Advanced Retrieval

Status: Completed for the initial development corpus.

- [x] Step 18: Enterprise dataset preparation
- [x] Step 19: Advanced document chunking
- [x] Step 20: Enterprise embedding and indexing
- [x] Step 21: BM25 keyword retrieval
- [x] Step 22: Weighted hybrid retrieval
- [x] Step 23: Cross-encoder reranking

Development retrieval-quality and frozen held-out diagnostics are documented;
their ranking depths differ and are not directly interchangeable.

### Phase 3 — RAG Integration

Status: In progress.

- [x] Step 24: Local LLM implementation and validation
- [x] Step 25: Retrieval-augmented answer generation and reusable orchestration (development validated; factuality limitations remain)
- [x] Step 26: Source citations and advisory evidence-span audit (automatic semantic gating not justified)

### Phase 4 — Evaluation and Performance

Status: In progress.

- [x] Step 27: Automated retrieval evaluation (development and held-out baselines)
- [x] Step 28: RAG factuality evaluation (provisional review; independent adjudication pending)
- [ ] Step 29: Comprehensive latency benchmarking (sequential held-out measured; concurrent/load study pending)
- [ ] Step 30: Performance optimisation
- [ ] Chunking configuration comparison
- [ ] Retrieval parameter optimisation
- [ ] Concurrent load testing
- [x] Final held-out evaluation (frozen baseline; no tuning)

### Phase 5 — Application and Deployment

Status: Completed for the local portfolio baseline.

- [x] Step 31: FastAPI backend (local service and real-model smoke test)
- [x] Step 32: Streamlit frontend (isolated environment, client/UI tests and loopback HTTP smoke)
- [x] Step 33: Monitoring and observability (process-local metrics and dashboard)
- [x] Step 34: Local deployment (prepared Intel macOS installation; preflight and real smoke)
- [x] Step 35: Final architecture documentation
- [x] Step 36: Portfolio and interview preparation

## 28. Project Constraints and Cost

The project is designed to operate without:

- Paid language model APIs.
- Paid cloud infrastructure.
- Subscription-based dependencies.
- Paid model inference services.

| Resource | Additional cost |
|---|---:|
| Development software | AUD $0.00 |
| Python dependencies | AUD $0.00 |
| Enterprise dataset | AUD $0.00 |
| Embedding model | AUD $0.00 |
| Reranking model | AUD $0.00 |
| Local language model | AUD $0.00 |
| Vector database | AUD $0.00 |
| External inference APIs | AUD $0.00 |
| Cloud infrastructure | AUD $0.00 |
| Total additional software/API expenditure | AUD $0.00 |

Existing hardware, electricity and internet
access costs are excluded.

## 29. Project Status

The project has progressed from a five-document
semantic search prototype to an advanced enterprise
retrieval system operating on 1,000 documents
and 11,999 indexed chunks.

Four retrieval strategies are implemented:

- Semantic vector retrieval.
- BM25 keyword retrieval.
- Weighted hybrid retrieval.
- Cross-encoder reranked retrieval.

A verified local language model inference engine
is also implemented and independently benchmarked.

The current implementation has passed 510 automated regression tests
across retrieval, generation, RAG integration, orchestration, API,
frontend, monitoring and deployment contracts, plus 46 evaluator/audit
tests and nine Streamlit interaction tests: 565 distinct automated tests.

Structured retrieval-augmented generation is integrated and has been
exercised with real enterprise evidence. Reusable orchestration and
automated development evaluation are implemented, with an advisory
claim-level evidence audit. Frozen held-out evaluation and provisional
assistant review are complete; independent human adjudication remains pending.
The local FastAPI service and Streamlit
frontend and monitoring dashboard have passed real loopback HTTP smoke
and automated UI checks. The prepared Intel macOS deployment has passed
preflight and real end-to-end verification. Architecture and portfolio
documentation are complete. This documentation-only checkpoint preserves
the 565-test software validation recorded at checkpoint 21; it does not
repeat model inference or the held-out run. Further optimisation, independent
factuality review, concurrent load and deployment hardening remain
future engineering work.

## 30. Author

Edith Giragossian

Independent AI engineering portfolio project.

GitHub repository:

https://github.com/edithgiragossian/enterprise-search

---

Built using open-source tools, local AI models,
reproducible engineering experiments and
measurable validation.
