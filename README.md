
# Enterprise Search & RAG System

## Project Overview

An Enterprise Search and Retrieval-Augmented Generation (RAG)
system designed to retrieve relevant information from enterprise
documents using semantic, keyword and hybrid search.

The project is built from scratch using free, open-source tools
and locally executed AI models.

The system currently supports basic document ingestion, persistent
vector storage, semantic document retrieval, enterprise dataset
profiling, reproducible evaluation dataset preparation,
document normalisation and metadata extraction.

A controlled development corpus of 1,000 enterprise documents
has been prepared for advanced ingestion and retrieval experiments.

Enterprise embedding and indexing are implemented. Future development will introduce
hybrid retrieval, reranking, RAG answer generation,
automated evaluation and performance optimisation.

## Project Objectives

- Build an end-to-end enterprise search and RAG system.
- Process realistic enterprise document collections.
- Compare document chunking strategies.
- Compare semantic, keyword and hybrid retrieval strategies.
- Evaluate retrieval quality using measurable metrics.
- Establish reproducible experimental datasets.
- Benchmark and optimise search latency.
- Generate answers supported by retrieved source documents.
- Deploy the system locally without paid infrastructure.

## Technology Stack

| Technology | Version or specification | Purpose |
|---|---|---|
| Python | 3.12.10 | Core development |
| PyTorch | 2.2.2 | Model execution |
| NumPy | 1.26.4 | Numerical operations |
| Sentence Transformers | 3.3.1 | Text embeddings |
| Transformers | 4.46.3 | Model and tokenizer integration |
| BGE | BAAI/bge-small-en-v1.5 | Embedding model |
| Qdrant Client | 1.20.1 | Vector storage and retrieval |
| EnterpriseRAG-Bench | v1.0.0 | Enterprise dataset and evaluation |
| Git and GitHub | Version control | Source code management |

## Current Features

### Foundational Search Pipeline

- Local CPU-based embedding generation
- 384-dimensional text embeddings
- Cosine similarity testing
- Persistent vector database storage
- Basic document ingestion pipeline
- Document metadata storage
- Semantic document retrieval
- Interactive command-line search
- Top-K document retrieval
- Similarity-based document ranking
- Search latency measurement
- Initial retrieval evaluation
- Benchmark documentation

### Enterprise Dataset Engineering

- Enterprise dataset acquisition and validation
- Automated document profiling
- UTF-8 encoding validation
- Duplicate document ID detection
- Document formatting analysis
- Embedding model token-length analysis
- Evaluation question coverage analysis
- Deterministic document sampling
- Ground-truth evidence preservation
- Reproducible dataset manifest generation
- Evidence-aware evaluation splitting
- Development and held-out test separation
- SHA-256 file integrity verification
- Dataset reproducibility testing
- Two-stage document normalisation
- Document metadata extraction
- Rule-based document classification
- Code-aware section heading detection
- Cross-version content and metadata validation

## Current System Architecture

### 1. Foundational Document Ingestion

    Sample Enterprise Documents
                |
                v
        BGE Embedding Model
                |
                v
       384-Dimensional Embeddings
                |
                v
        Qdrant Vector Database

### 2. Semantic Retrieval

    User Search Query
                |
                v
        BGE Query Embedding
                |
                v
        Qdrant Similarity Search
                |
                v
        Top-K Ranked Documents
                |
                v
        Search Results and Latency

### 3. Enterprise Dataset Preparation

    EnterpriseRAG-Bench
                |
                v
      5,000 Confluence Documents
                |
                v
      Document Profiling and Validation
                |
                v
      Evaluation Coverage Analysis
                |
                v
      Deterministic Document Sampling
                |
                v
      1,000-Document Development Corpus
                |
                v
      Evidence-Aware Evaluation Splitting
             /             \
            v               v
     43 Development     18 Held-Out
        Questions       Test Questions

The foundational search pipeline and enterprise dataset
preparation pipeline are operational.

Enterprise normalisation and metadata extraction are operational.
Token-aware chunking is completed and validated.
Enterprise embedding generation and vector database integration are complete. The next stage is BM25 keyword retrieval.

## Project Structure

    enterprise-search/
    |
    |-- ingest_test.py
    |-- search_test.py
    |-- profile_dataset.py
    |-- build_dataset.py
    |-- split_evaluation.py
    |-- normalise_documents.py
    |-- normalise_documents_v2.py
    |-- extract_metadata.py
    |-- requirements.txt
    |-- README.md
    |-- BENCHMARKS.md
    |-- DATASET_PROFILE.md
    |-- NORMALISATION_REPORT.md
    |-- METADATA_REPORT.md
    |-- .gitignore
    |
    |-- data/
    |   |-- raw/
    |   |   |-- confluence/
    |   |   |-- confluence_slice_0001.zip
    |   |
    |   |-- processed/
    |   |   |-- development_manifest.json
    |   |   |-- normalised_documents.jsonl
    |   |   |-- normalised_documents_v2.jsonl
    |   |   |-- enriched_documents_v1.jsonl
    |   |   |-- enriched_documents_v2.jsonl
    |   |
    |   |-- evaluation/
    |       |-- questions.jsonl
    |       |-- development_questions.jsonl
    |       |-- test_questions.jsonl
    |
    |-- .venv/
    |-- qdrant_storage/

The virtual environment, raw datasets, generated evaluation
files, dataset manifests and vector database storage are
excluded from Git version control.

## Python Modules

| File | Responsibility |
|---|---|
| ingest_test.py | Basic document ingestion and vector storage |
| search_test.py | Semantic retrieval and latency measurement |
| profile_dataset.py | Enterprise document profiling and validation |
| build_dataset.py | Deterministic development corpus construction |
| split_evaluation.py | Evidence-aware evaluation dataset splitting |
| normalise_documents.py | Conservative document normalisation |
| normalise_documents_v2.py | Experimental advanced normalisation |
| extract_metadata.py | Document metadata extraction and validation |

## Enterprise Dataset

The project uses EnterpriseRAG-Bench, a benchmark dataset
containing simulated enterprise documents and associated
evaluation questions.

Official dataset repository:

https://github.com/onyx-dot-app/EnterpriseRAG-Bench

### Dataset Configuration

| Property | Value |
|---|---|
| Dataset version | v1.0.0 |
| Selected source | Confluence |
| Selected archive | confluence_slice_0001.zip |
| Document format | Plain text |
| Available documents | 5,000 |
| Original evaluation questions | 500 |
| Archive integrity | SHA-256 verified |
| Processing environment | Local CPU |

## Enterprise Dataset Profiling Results

### Document Quality

| Metric | Result |
|---|---:|
| Documents analysed | 5,000 |
| Valid non-empty documents | 5,000 |
| Empty documents | 0 |
| UTF-8 encoding errors | 0 |
| File read errors | 0 |
| Invalid filenames | 0 |
| Unique document IDs | 5,000 |
| Duplicate document ID occurrences | 0 |
| Basic validation rate | 100% |

### Document Formatting

| Formatting characteristic | Documents | Percentage |
|---|---:|---:|
| Markdown headings | 1,304 | 26.08% |
| Escaped newlines | 1,079 | 21.58% |
| Escaped quotation marks | 1,047 | 20.94% |

Formatting categories may overlap.

Escaped characters may represent legitimate code or
configuration content rather than formatting errors.

### Document Length and Model Compatibility

| Metric | Result |
|---|---:|
| Average characters per document | 9,829.17 |
| Average words per document | 1,288.25 |
| Average tokens per document | 2,574.60 |
| Median tokens per document | 2,529 |
| Maximum document tokens | 8,030 |
| Embedding model sequence limit | 512 tokens |
| Documents exceeding model limit | 4,913 |
| Percentage exceeding model limit | 98.26% |
| Profiling duration | 23.32 seconds |
| Profiling throughput | 214.41 documents/second |

### Key Engineering Finding

98.26% of the available enterprise documents exceed the
embedding model's maximum sequence length.

Embedding complete documents without chunking would risk
significant information loss through input truncation.

This finding establishes an empirical requirement for
document chunking and token-length validation.

The reported profiling duration excludes tokenizer
initialisation and initial file discovery.

## Evaluation Dataset Coverage

The original 500 evaluation questions were checked against
the available Confluence documents using their expected
document identifiers.

| Coverage category | Questions | Percentage |
|---|---:|---:|
| Fully covered | 61 | 12.20% |
| Partially covered | 53 | 10.60% |
| Uncovered | 356 | 71.20% |
| No expected document IDs | 30 | 6.00% |
| Total | 500 | 100.00% |

Only fully covered questions were selected for the initial
enterprise retrieval experiments.

Coverage measures evidence availability, not retrieval accuracy.

## Reproducible Development Corpus

A controlled corpus was constructed to reduce computational
requirements during repeated retrieval experiments.

| Parameter | Value |
|---|---:|
| Available documents | 5,000 |
| Required evidence documents | 128 |
| Additional sampled documents | 872 |
| Selected development documents | 1,000 |
| Eligible evaluation questions | 61 |
| Random seed | 42 |

The sampling process preserves all required evidence documents
before selecting additional documents without replacement.

A dataset manifest records the selected document identifiers
and their relative file paths.

The original documents remain unchanged.

Repeated execution produced an identical manifest SHA-256
checksum under the current environment.

## Evaluation Methodology

The 61 eligible questions were divided into development and
held-out test sets.

Questions sharing expected evidence documents were grouped
together before splitting.

The splitting algorithm evaluates candidate configurations
using split-size deviation and question-category distribution.

### Evaluation Split Results

| Metric | Development | Held-out test |
|---|---:|---:|
| Questions | 43 | 18 |
| Percentage | 70.49% | 29.51% |
| Unique evidence documents | 89 | 39 |

### Validation Results

| Validation | Result |
|---|---|
| Overlapping question IDs | 0 |
| Overlapping expected document IDs | 0 |
| Required evidence preserved | PASSED |
| Manifest integrity | PASSED |
| Evaluation file integrity | PASSED |
| Manifest reproducibility | PASSED |
| Evaluation split reproducibility | PASSED |

The development questions will be used for configuration
optimisation and retrieval experimentation.

The held-out questions will be reserved for final evaluation.

Both evaluation sets use the same 1,000-document corpus.

Evaluation questions, gold answers and answer facts must
not be included in the searchable document index.

Detailed dataset statistics, methodology, checksums,
reproduction instructions and limitations are available in
[DATASET_PROFILE.md](DATASET_PROFILE.md).

## Initial Embedding Test Results

| Metric | Result |
|---|---:|
| Documents processed | 5 |
| Documents stored | 5 |
| Embedding dimensions | 384 |
| Related sentence similarity | 0.8464 |
| Unrelated sentence similarity | 0.4434 |
| Unrelated sentence similarity | 0.4157 |

## Semantic Search Benchmark

### Experiment 001 — Initial Baseline

| Metric | Result |
|---|---:|
| Documents indexed | 5 |
| Search queries evaluated | 5 |
| Successful test queries | 5/5 |
| Top-K retrieval | 3 |
| Hit Rate@1 | 100% |
| Hit Rate@3 | 100% |
| Precision@1 | 100% |
| Precision@3 | 33.33% |
| Recall@3 | 100% |
| Mean Reciprocal Rank | 1.000 |
| Mean search latency | 604.99 ms |
| Median search latency | 556.87 ms |
| Minimum search latency | 553.58 ms |
| Maximum search latency | 801.31 ms |

These results represent an initial controlled experiment
using five fictional enterprise documents and five manually
selected search queries.

They do not represent production-level retrieval accuracy
or performance.

Search latency includes query embedding generation and
vector retrieval, excluding model initialisation.

No retrieval benchmarks have yet been performed on the
new 1,000-document enterprise corpus.

Detailed experimental results, methodology and limitations
are available in [BENCHMARKS.md](BENCHMARKS.md).

## Document Chunking Experiments

| Experiment | Content-token budget | Overlap |
|---|---:|---:|
| A | 128 | 32 |
| B | 256 | 50 |
| C | 384 | 64 |
| D | 480 | 64 |

Implemented chunking strategies include:

- Fixed-size token-based chunking
- Recursive chunking
- Structure-aware chunking

Final embedding inputs must remain within the model's
512-token limit, including special tokens and any
additional title or section context.

Chunking configurations will be compared using retrieval
quality, processing performance, storage requirements
and search latency.

Fixed V2 Configuration B is the initial embedding baseline. Final selection remains subject to retrieval evaluation.

## Running the Current Prototype

Activate the existing local virtual environment:

    source .venv/bin/activate

Run the basic document ingestion pipeline:

    python ingest_test.py

Run the semantic search application:

    python search_test.py

Enter a natural-language search question when prompted.

Example:

    How many holidays do I get each year?

The application retrieves the three highest-scoring documents
and displays their similarity scores, department metadata,
document text and search latency.

The current prototype requires the embedding model to be
available in the local model cache and the Qdrant collection
to have been created.

## Reproducing Enterprise Dataset Preparation

The original dataset archive and evaluation questions must
first be downloaded from the official EnterpriseRAG-Bench
repository.

Expected local dataset paths:

    data/raw/confluence/
    data/evaluation/questions.jsonl

Run the document profiling script:

    python profile_dataset.py

Generate the development corpus manifest:

    python build_dataset.py

Generate the development and held-out evaluation sets:

    python split_evaluation.py

Verify the manifest checksum:

    shasum -a 256 data/processed/development_manifest.json

Verify evaluation question counts:

    wc -l data/evaluation/*.jsonl

Verify evaluation file integrity:

    shasum -a 256 data/evaluation/*.jsonl

These operations do not generate enterprise document
embeddings or modify the existing vector database.

## Project Documentation

| Document | Description |
|---|---|
| [README.md](README.md) | Project overview, architecture and development status |
| [BENCHMARKS.md](BENCHMARKS.md) | Retrieval experiments and performance benchmarks |
| [DATASET_PROFILE.md](DATASET_PROFILE.md) | Dataset profiling, sampling, evaluation methodology and reproducibility |
| [NORMALISATION_REPORT.md](NORMALISATION_REPORT.md) | Normalisation experiments, integrity and validation |
| [METADATA_REPORT.md](METADATA_REPORT.md) | Metadata extraction, classification and validation |

## Development Roadmap

### Phase 1 — Foundation

- [x] Development environment setup
- [x] Embedding model integration
- [x] Vector database configuration
- [x] Basic document ingestion
- [x] Semantic document retrieval
- [x] Initial retrieval testing
- [x] Initial latency measurement
- [x] Baseline benchmark documentation

### Phase 2 — Advanced Retrieval

- [x] Enterprise dataset acquisition
- [x] Dataset integrity verification
- [x] Automated document profiling
- [x] Embedding model compatibility analysis
- [x] Evaluation coverage analysis
- [x] Deterministic development corpus construction
- [x] Dataset manifest generation
- [x] Evidence-aware evaluation splitting
- [x] Dataset integrity and reproducibility testing
- [x] Dataset preparation documentation
- [x] Document normalisation
- [x] Metadata extraction
- [x] Document chunking
- [ ] Advanced document ingestion
- [x] Enterprise embedding generation
- [x] Enterprise vector indexing
- [ ] BM25 keyword search
- [ ] Hybrid search
- [ ] Reciprocal Rank Fusion (RRF)
- [ ] Cross-encoder reranking

### Phase 3 — RAG Integration

- [ ] Local large language model integration
- [ ] RAG answer generation
- [ ] Source citations

### Phase 4 — Evaluation and Performance

- [ ] Automated retrieval evaluation
- [ ] Chunking configuration benchmarking
- [ ] RAG factuality evaluation
- [ ] P50, P95 and P99 latency benchmarking
- [ ] Concurrent load testing
- [ ] Performance profiling
- [ ] Retrieval optimisation
- [ ] Final held-out evaluation

### Phase 5 — Application and Deployment

- [ ] FastAPI backend
- [ ] Streamlit frontend
- [ ] Monitoring and observability
- [ ] Local deployment
- [ ] Final architecture documentation

## Development Environment

| Component | Specification |
|---|---|
| Computer | iMac 27-inch (2020) |
| Operating system | macOS Sonoma 14.6.1 |
| Processor | Intel Core i7, 3.8 GHz, 8 cores |
| Memory | 32 GB RAM |
| Architecture | x86_64 |
| Model execution | Local CPU |
| Vector database | Qdrant local storage |

## Current Limitations

### Search Prototype

- Only five fictional enterprise documents are currently indexed.
- Limited number of initial evaluation queries.
- Fixed Top-K retrieval.
- No similarity score threshold.
- No keyword or hybrid retrieval.
- No cross-encoder reranking.
- No automated relevance evaluation.
- No RAG answer generation.
- No production-level load testing.
- Local Qdrant storage rather than a production server.

### Enterprise Dataset

- Only the first Confluence dataset slice is included.
- The development corpus contains 1,000 documents.
- The corpus is deliberately enriched with required evidence.
- Only 61 evaluation questions are eligible.
- The held-out test set contains only 18 questions.
- Two question categories are absent from the held-out set.
- Ground-truth separation does not eliminate all possible
  evaluation leakage.
- Duplicate document content has not been investigated.
- Enterprise document chunking is completed and validated.
- Normalisation V2 remains experimental.
- Metadata classification and heading detection are heuristic.
- Enterprise embeddings and vector indexing are complete.
- Retrieval accuracy on the enterprise corpus is not yet measured.
- Results are not directly comparable with the full
  EnterpriseRAG-Bench leaderboard.

## Project Constraints

- Zero additional software and service expenditure.
- No paid AI APIs.
- No paid cloud infrastructure.
- No subscription-based dependencies.
- Local processing wherever possible.
- Reproducible engineering experiments.
- Preservation of original dataset files.

## Cost Summary

| Resource | Additional cost |
|---|---:|
| Development software | AUD $0.00 |
| Python dependencies | AUD $0.00 |
| Embedding model | AUD $0.00 |
| Vector database | AUD $0.00 |
| Enterprise dataset | AUD $0.00 |
| External AI APIs | AUD $0.00 |
| Cloud infrastructure | AUD $0.00 |
| Total additional expenditure | AUD $0.00 |

## Project Status

Currently under active development.

Phase 1 — Foundation has been completed.

Phase 2 — Advanced Retrieval is in progress.

The foundational document ingestion and semantic retrieval
pipeline is operational.

The initial semantic search benchmark has been completed.

Enterprise dataset profiling, deterministic corpus construction,
evaluation splitting, integrity verification and reproducibility
testing have been completed.

A controlled corpus of 1,000 enterprise documents and
61 evaluation questions has been prepared.

Both normalisation versions and their metadata enrichment
pipelines have been implemented and validated.

Enterprise embedding generation and indexing are complete.

Next milestone: BM25 keyword retrieval.



## Document Normalisation Pipeline

The project implements a reproducible, two-stage
document normalisation pipeline for preparing
enterprise documents for downstream RAG processing.

### Version 1: Basic Normalisation

- Standardises document line endings.
- Removes leading Unicode byte order marks.
- Removes unnecessary boundary newline characters.
- Detects escaped newline and quotation patterns.
- Preserves original source documents.
- Maintains SHA-256 content fingerprints.

### Version 2: Experimental Advanced Normalisation

- Identifies potential export formatting issues.
- Applies heuristic-based escaped newline detection.
- Introduces conservative technical content safeguards.
- Preserves ambiguous documents.
- Records transformation decisions and data lineage.
- Maintains a separate experimental dataset.

### Normalisation Results

| Metric | Result |
|---|---:|
| Development corpus | 1,000 documents |
| V1 modified documents | 468 |
| Documents containing escaped patterns | 253 |
| Initial advanced decoding candidates | 152 |
| Candidates excluded by safety filters | 44 |
| V2 modified documents | 108 |
| V2 preserved documents | 892 |
| Restored newlines | 15,077 |
| Additional paragraph segments | 2,979 |
| Independent validation errors | 0 |
| Reproducible V2 executions | 3/3 |
| Mean reported V2 throughput | 3,828.29 docs/s |

### Normalisation Architecture

    Raw Confluence Documents
              |
              v
    Development Dataset Manifest
              |
              v
    Basic Normalisation (V1)
              |
              v
    Heuristic Detection
              |
              v
    Conservative Safety Filters
              |
              v
    Experimental Normalisation (V2)
              |
              v
    Metadata Extraction (Implemented for V1 and V2)
              |
              v
    Document Chunking (Implemented)

### Implementation Files

| File | Purpose |
|---|---|
| normalise_documents.py | Basic document normalisation |
| normalise_documents_v2.py | Experimental advanced normalisation |
| NORMALISATION_REPORT.md | Detailed experiments and validation |

### Reproduce Normalisation

Activate the existing Python virtual environment:

    source .venv/bin/activate

Ensure the development dataset manifest and raw
source documents are available.

Execute Version 1:

    python normalise_documents.py

Execute Version 2:

    python normalise_documents_v2.py

Verify generated dataset fingerprints:

    shasum -a 256 data/processed/normalised_documents*.jsonl

### Engineering Principles

- Reproducible data processing.
- Conservative text transformations.
- Original source preservation.
- Data versioning and lineage.
- Independent integrity validation.
- Controlled experimental comparison.
- Local execution without paid APIs.

### Current Limitations

Version 2 remains experimental.

The normalisation heuristic has not been validated
against manually labelled ground truth.

Independent validation confirms transformation
consistency and metadata integrity, not semantic
correctness.

Retrieval quality improvements have not yet been
measured.

Both normalisation versions are preserved for a
future controlled retrieval ablation study.

### Detailed Technical Report

See [NORMALISATION_REPORT.md](NORMALISATION_REPORT.md)
for the complete normalisation methodology,
experimental results, performance measurements,
validation results and engineering limitations.

### Normalisation Milestone Status

- [x] Basic normalisation.
- [x] Escaped character investigation.
- [x] Heuristic detection.
- [x] Conservative safety filters.
- [x] Advanced normalisation.
- [x] Data lineage implementation.
- [x] File integrity verification.
- [x] Reproducibility verification.
- [x] Independent record-level validation.
- [x] Technical documentation.
- [ ] Automated regression testing.
- [x] Metadata extraction.
- [x] Document chunking.
- [x] Enterprise embedding generation.
- [ ] Retrieval ablation study.

Additional project expenditure: $0.00 AUD.

---

## Document Metadata Extraction

Implemented a reproducible metadata enrichment pipeline
for both normalisation versions of the 1,000-document
enterprise development corpus.

### Implemented Capabilities

- Title and date candidate extraction
- Twenty rule-based document classification categories
- Multi-label document classification
- Code-aware heading detection
- Heading line positions
- BGE tokenizer-based document statistics
- SHA-256 integrity validation
- Cross-version consistency checks
- Deterministic JSONL output

### Results

| Metric | V1 | V2 |
|---|---:|---:|
| Documents enriched | 1,000 | 1,000 |
| Heading coverage | 62.5% | 72.7% |
| Detected headings | 9,223 | 10,809 |
| Total tokens | 2,460,327 | 2,428,294 |
| Processing time (seconds) | 4.49 | 4.39 |
| Independent validation | Passed | Passed |
| Reproducibility | Passed | Passed |

Document type candidate coverage: 62.5%.

Documents exceeding the 512-token model limit: 96.1%.

### Reproduce

    python extract_metadata.py

See [METADATA_REPORT.md](METADATA_REPORT.md) for the
complete metadata extraction report.

### Milestone Status

- [x] Metadata profiling
- [x] Metadata schema design
- [x] Metadata extraction implementation
- [x] Document classification
- [x] Code-aware heading detection
- [x] Independent validation
- [x] Reproducibility testing
- [x] Token-aware document chunking
- [x] Enterprise document embedding and indexing

Classification and heading detection remain heuristic.
Enterprise retrieval quality has not yet been evaluated.

Next milestone: BM25 keyword retrieval.

Additional project expenditure: AUD $0.00.

## Advanced Document Chunking

The project implements three token-aware chunking strategies:

- Fixed-token chunking.
- Recursive boundary-aware chunking.
- Structure-aware chunking with section metadata.

### Experimental results

| Strategy | Datasets | Total chunks |
|---|---:|---:|
| Fixed-token | 8 | 103713 |
| Recursive | 4 | 47954 |
| Structure-aware | 2 | 35846 |
| Total | 14 | 187513 |

All 187513 experimental chunks passed automated integrity
validation, including token limits, source preservation,
metadata checks and globally unique chunk identities.

### Implementation modules

- `chunk_documents.py`
- `recursive_chunk_documents.py`
- `structure_chunk_documents.py`
- `validate_chunks.py`

### Technical report

See [CHUNKING_REPORT.md](CHUNKING_REPORT.md) for experimental
results, validation, reproduction instructions and limitations.

### Current milestone

- [x] Fixed-token chunking
- [x] Recursive chunking
- [x] Structure-aware chunking
- [x] Automated chunk validation
- [x] Preprocessing strategy comparison
- [x] Enterprise embedding generation and indexing
- [ ] Retrieval-quality evaluation

The initial embedding baseline is `fixed_v2_B.jsonl`,
containing 11999 chunks from 1000 source documents.

All processing remains local and free of paid API usage.

## Enterprise Embedding and Semantic Retrieval

The enterprise embedding and semantic retrieval
pipeline has been implemented and functionally tested.

| Metric | Result |
|---|---:|
| Indexed documents | 1,000 |
| Indexed chunks | 11,999 |
| Vector dimensions | 384 |
| Embedding pipeline duration | 7.75 min |
| Overall indexing throughput | 25.79 chunks/sec |
| Independent validation duration | 5.71 sec |
| Mean subsequent-query latency | 27.31 ms |
| Automated semantic search tests | 20/20 passed |

### Implemented Modules

| Module | Responsibility |
|---|---|
| embed_documents.py | Embedding generation and persistent indexing |
| validate_embeddings.py | Independent database integrity validation |
| test_embedding_recovery.py | Controlled interruption and recovery testing |
| semantic_search.py | Enterprise semantic retrieval |
| test_semantic_search.py | Automated retrieval functional testing |

### Completed Capabilities

- [x] Local embedding generation
- [x] Persistent enterprise vector indexing
- [x] Deterministic point identities
- [x] Resumable embedding pipeline
- [x] Independent database integrity validation
- [x] Interrupted-run recovery testing
- [x] Enterprise semantic search
- [x] Metadata filtering
- [x] Structured JSON search responses
- [x] Automated semantic search testing

See [Embedding and Retrieval Report](EMBEDDING_REPORT.md)
for configuration, benchmark results, validation,
reproduction instructions and limitations.

Formal retrieval accuracy and production performance
remain subject to future evaluation.

The next milestone is BM25 keyword retrieval.




## BM25 Keyword Retrieval

The project includes a persistent SQLite-based BM25
keyword retrieval engine with technical identifier
tokenisation, metadata filtering, deterministic ranking
and structured JSON output.

### Implementation Results

| Metric | Result |
|---|---:|
| Documents | 1,000 |
| Indexed chunks | 11,999 |
| Lexical tokens | 1,742,266 |
| Vocabulary | 60,985 |
| Postings | 1,323,106 |
| Index build duration | 24.64 seconds |
| Index size | 264.43 MiB |
| Independent validation | PASSED |
| Automated tests | 45/45 PASSED |

### Implementation Files

- `keyword_search.py`
- `validate_keyword_index.py`
- `test_keyword_search.py`
- [BM25 implementation report](BM25_REPORT.md)

### Usage

Build or validate the persistent index:

```bash
python keyword_search.py --build
```

Run keyword retrieval:

```bash
python keyword_search.py --query "rollback" --top-k 5
```

Run independent index validation:

```bash
python validate_keyword_index.py
```

Run automated tests:

```bash
python -m unittest -v test_keyword_search
```

### Current Retrieval Architecture

Both semantic vector retrieval and BM25 keyword retrieval
are implemented and independently validated.

The next milestone is hybrid retrieval using Reciprocal
Rank Fusion, followed by cross-encoder reranking and
formal retrieval evaluation.



## Hybrid Retrieval and Comparative Benchmarking

Completed: 26 December 2026

Implemented configurable weighted Reciprocal Rank
Fusion combining semantic vector retrieval and
BM25 keyword retrieval.

### Hybrid Retrieval Features

- Configurable RRF smoothing constant and weights
- Independent candidate retrieval depths
- Chunk-level candidate deduplication
- Deterministic fusion ranking
- Original retrieval score preservation
- Metadata filtering
- Source provenance
- Explicit failure propagation
- Context-managed resource cleanup
- JSON command-line output
- Automated integration testing

### Automated Validation

| Retrieval suite | Passing tests |
|---|---:|
| Semantic | 20 |
| BM25 | 45 |
| Hybrid | 51 |
| Combined | 116 |

All hybrid tests passed in 11.553 seconds.

### Comparative Performance

Benchmark configuration:

- 1,000 enterprise documents
- 11,999 indexed chunks
- 10 exploratory queries
- 10 repetitions per query
- 300 measured searches
- 15 warm-up searches
- Local CPU execution

| Engine | Mean (ms) | P95 (ms) | P99 (ms) | QPS |
|---|---:|---:|---:|---:|
| Semantic | 26.81 | 30.63 | 31.06 | 37.30 |
| BM25 | 70.05 | 171.87 | 193.86 | 14.28 |
| Hybrid | 106.49 | 201.39 | 225.94 | 9.39 |

All three retrieval engines achieved 100% observed
ranking stability across the benchmark workload.

Hybrid fusion required only 0.373 ms on average.

The complete benchmark finished in 20.34 seconds.

These measurements describe exploratory retrieval
performance, not formal retrieval accuracy or
concurrent production serving capacity.

### Usage

Run hybrid retrieval:

    python hybrid_search.py --query "model deployment requirements" --top-k 5

Run automated tests:

    python -m unittest -v test_hybrid_search

Run comparative benchmarking:

    python -u benchmark_hybrid_search.py --repetitions 10 --warmup 5

### Documentation

See [HYBRID_REPORT.md](HYBRID_REPORT.md) for the
complete architecture, methodology, validation,
performance results and limitations.

Next milestone: Cross-Encoder Reranking.



---

## Cross-Encoder Reranking

Implemented a locally executed second-stage neural
reranking pipeline using MiniLM.

### Capabilities

- Hybrid semantic and BM25 candidate retrieval.
- Weighted reciprocal rank fusion.
- Cross-encoder relevance scoring.
- Configurable candidate depth and batch size.
- Optional relevance threshold filtering.
- Deterministic ranking and duplicate validation.
- Original retrieval score preservation.
- Source metadata and provenance preservation.
- Token budget management.
- Pinned model revision and weight verification.
- Local-only model loading.
- Structured JSON output.
- Component-level latency instrumentation.

### Model Configuration

| Parameter | Value |
|---|---|
| Model | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Parameters | 22.7 million |
| Device | CPU |
| Maximum sequence length | 512 |
| Reranking depth | 20 |
| Batch size | 1 |
| Final results | 5 |
| Relevance threshold | Disabled |

### Integrated Retrieval Benchmark

Measured on an Intel iMac using 400 searches
across four retrieval strategies.

| Strategy | Mean ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| Semantic | 26.01 | 30.54 | 31.86 |
| BM25 | 68.92 | 144.50 | 205.07 |
| Hybrid | 113.92 | 241.53 | 284.44 |
| Reranked | 496.72 | 620.61 | 689.98 |

All strategies demonstrated stable rankings
across ten repeated exploratory queries.

These measurements represent sequential
retrieval performance, not concurrent
production throughput or labelled accuracy.

### Automated Validation

| Component | Passed tests |
|---|---:|
| Semantic retrieval | 20 |
| BM25 retrieval | 45 |
| Hybrid retrieval | 51 |
| Cross-encoder reranking | 43 |
| Total | 159 |

All retrieval regression tests passed.

### Usage

```bash
python reranker.py --query "rollback" --top-k 5
```

JSON output:

```bash
python reranker.py --query "rollback" --top-k 5 --json
```

Metadata filtering:

```bash
python reranker.py --query "model deployment requirements" --document-type prd
```

Run regression tests:

```bash
python -m unittest discover -s . -p "test_reranker.py" -v
```

Run the integrated benchmark:

```bash
python benchmark_reranked_search.py --repetitions 10 --warmup 5
```

### Documentation

See [RERANKING_REPORT.md](RERANKING_REPORT.md)
for model selection, implementation details,
CPU benchmarking, regression results,
performance analysis and known limitations.

### Next Milestone

Local language model integration and
retrieval-augmented answer generation.
