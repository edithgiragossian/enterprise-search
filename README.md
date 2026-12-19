
# Enterprise Search & RAG System

## Project Overview

An Enterprise Search and Retrieval-Augmented Generation (RAG)
system designed to retrieve relevant information from enterprise
documents using semantic, keyword and hybrid search.

The project is built from scratch using free, open-source tools
and locally executed AI models.

## Technology Stack

- Python 3.12.10
- PyTorch 2.2.2
- NumPy 1.26.4
- Sentence Transformers 3.3.1
- Transformers 4.46.3
- BAAI/bge-small-en-v1.5
- Qdrant Client 1.20.1

## Current Features

- Local CPU-based embedding generation
- 384-dimensional text embeddings
- Cosine similarity testing
- Persistent vector database storage
- Document ingestion pipeline
- Document metadata storage

## Initial Test Results

| Metric | Result |
|---|---|
| Documents processed | 5 |
| Documents stored | 5 |
| Embedding dimensions | 384 |
| Related sentence similarity | 0.8464 |
| Unrelated sentence similarity | 0.4434 |
| Unrelated sentence similarity | 0.4157 |

## Development Roadmap

- [x] Development environment setup
- [x] Embedding model integration
- [x] Vector database configuration
- [x] Basic document ingestion
- [ ] Semantic document retrieval
- [ ] Enterprise dataset integration
- [ ] Document chunking
- [ ] BM25 keyword search
- [ ] Hybrid search
- [ ] Reranking
- [ ] RAG answer generation
- [ ] Source citations
- [ ] Retrieval evaluation
- [ ] P95 and P99 latency benchmarking
- [ ] FastAPI backend
- [ ] Streamlit frontend
- [ ] Local deployment

## Development Environment

- macOS Sonoma
- Intel Core i7
- 32 GB RAM
- Local CPU processing

## Project Constraints

- Zero software and service expenditure
- No paid AI APIs
- No paid cloud infrastructure
- Local processing wherever possible

## Project Status

Currently under active development.
