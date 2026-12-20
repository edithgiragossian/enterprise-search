
# Enterprise Search & RAG System

## Project Overview

An Enterprise Search and Retrieval-Augmented Generation (RAG)
system designed to retrieve relevant information from enterprise
documents using semantic, keyword and hybrid search.

The project is built from scratch using free, open-source tools
and locally executed AI models.

The system currently supports document ingestion, persistent
vector storage and semantic document retrieval.

Future development will introduce hybrid retrieval, reranking,
RAG answer generation, automated evaluation and performance
optimisation.

## Project Objectives

- Build an end-to-end enterprise search and RAG system.
- Compare semantic, keyword and hybrid retrieval strategies.
- Evaluate retrieval quality using measurable metrics.
- Benchmark and optimise search latency.
- Generate answers supported by retrieved source documents.
- Deploy the system locally without paid infrastructure.

## Technology Stack

- Python 3.12.10
- PyTorch 2.2.2
- NumPy 1.26.4
- Sentence Transformers 3.3.1
- Transformers 4.46.3
- BAAI/bge-small-en-v1.5
- Qdrant Client 1.20.1
- Git and GitHub

## Current Features

- Local CPU-based embedding generation
- 384-dimensional text embeddings
- Cosine similarity testing
- Persistent vector database storage
- Document ingestion pipeline
- Document metadata storage
- Semantic document retrieval
- Interactive command-line search
- Top-K document retrieval
- Similarity-based document ranking
- Search latency measurement
- Initial retrieval evaluation
- Benchmark documentation

## Current System Architecture

Document Ingestion:

    Enterprise Documents
            |
            v
    BGE Embedding Model
            |
            v
    384-Dimensional Embeddings
            |
            v
    Qdrant Vector Database

Semantic Retrieval:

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

## Project Structure

    enterprise-search/
    |
    |-- ingest_test.py
    |-- search_test.py
    |-- requirements.txt
    |-- README.md
    |-- BENCHMARKS.md
    |-- .gitignore
    |-- .venv/             # Local environment
    |-- qdrant_storage/    # Local vector storage

The virtual environment and vector database storage are
excluded from Git version control.

## Initial Embedding Test Results

| Metric | Result |
|---|---|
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

Detailed experimental results, methodology and limitations
are available in [BENCHMARKS.md](BENCHMARKS.md).

## Running the Current Prototype

Activate the existing local virtual environment:

    source .venv/bin/activate

Run the document ingestion pipeline:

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

- [ ] Enterprise dataset integration
- [ ] Document chunking
- [ ] Advanced document ingestion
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
- [ ] RAG factuality evaluation
- [ ] P50, P95 and P99 latency benchmarking
- [ ] Concurrent load testing
- [ ] Performance profiling
- [ ] Retrieval optimisation

### Phase 5 — Application and Deployment

- [ ] FastAPI backend
- [ ] Streamlit frontend
- [ ] Monitoring and observability
- [ ] Local deployment
- [ ] Final architecture documentation

## Development Environment

- iMac 27-inch (2020)
- macOS Sonoma 14.6.1
- Intel Core i7, 3.8 GHz, 8 cores
- 32 GB RAM
- Local CPU processing

## Current Limitations

- Small fictional enterprise dataset
- Limited number of evaluation queries
- Fixed Top-K retrieval
- No similarity score threshold
- No keyword or hybrid retrieval
- No cross-encoder reranking
- No automated relevance evaluation
- No RAG answer generation
- No production-level load testing
- Local Qdrant storage rather than a production server

## Project Constraints

- Zero software and service expenditure
- No paid AI APIs
- No paid cloud infrastructure
- No subscription-based dependencies
- Local processing wherever possible

## Project Status

Currently under active development.

The foundational document ingestion and semantic retrieval
pipeline is operational.

The initial semantic search benchmark has been completed.

Next milestone: Enterprise dataset integration and advanced
document processing.
