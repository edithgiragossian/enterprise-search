# Enterprise Search & RAG — System architecture

## 1. Scope

A local, CPU-oriented enterprise retrieval and question-answering prototype
implemented in Python and verified on a prepared Intel iMac environment.
The system profiles 5,000 documents, constructs a 1,000-document development
corpus, indexes 11,999 chunks and provides document search and structured
RAG answers. It runs without paid AI inference APIs. This is a local
portfolio baseline, not a multi-tenant production service.

## 2. Offline preparation and online inference

```mermaid
flowchart TD
    A["EnterpriseRAG-Bench data"] --> B["Profile and construct corpus"]
    B --> C["Normalize documents and extract metadata"]
    C --> D["Token-aware document chunking"]
    D --> E["BGE-small-en-v1.5 embeddings: 384 dimensions"]
    D --> F["Lexical tokenization"]
    E --> G[("Qdrant local vector storage")]
    F --> H[("SQLite BM25 index")]
    Q["User query"] --> S["Semantic retrieval"]
    Q --> K["BM25 retrieval"]
    G --> S
    H --> K
    S --> R["Weighted reciprocal rank fusion"]
    K --> R
    R --> X["MiniLM cross-encoder reranking"]
    X --> Y["Ranked passages and source metadata"]
    Y --> Z["Document search results"]
    Y --> P["Deduplicate and pack evidence within token budget"]
    P --> L["Qwen2.5-1.5B-Instruct GGUF"]
    L --> V["Validate structured claims and references"]
    V --> W["Answer and advisory citation excerpts"]
```

The preparation pipeline is separate from online inference. The database
stores prepared document vectors and provenance; lexical search uses
a persistent BM25 index. The online application loads existing resources
rather than rebuilding indexes for each question.

## 3. Runtime topology and resource ownership

```mermaid
flowchart LR
    U["User browser"] --> UI["Streamlit UI: localhost 8501"]
    UI --> C["HTTP client"]
    C --> API["FastAPI: localhost 8000"]
    API --> M["Process-local health and metrics"]
    API --> G["Single active request gate"]
    G --> W["Dedicated model worker thread"]
    W --> E["Reusable RAGEngine"]
    E --> R["RerankedSearchEngine"]
    R --> V[("Qdrant local index")]
    R --> B[("SQLite lexical index")]
    E --> L["LocalLLMEngine: llama.cpp"]
    E --> A["Structured answer / evidence"]
    A --> D["Advisory citation audit"]
    D --> API
```

Both processes bind to loopback. The launcher starts the API before
the UI, checks readiness and cleans up its processes when stopped.
The backend constructs and closes its model/index resources on the same
dedicated worker thread. An active-request lock rejects overlapping
inference requests with HTTP 503 and a retry hint, avoiding an unbounded
queue and cross-thread access to the local index. Health and metrics
remain separate from model inference. The UI has its own pinned Python
environment and communicates through the HTTP client rather than loading
models itself.

## 4. Component map

| Responsibility | Implementation |
|---|---|
| Dataset profiling, corpus creation, split | `profile_dataset.py`, `build_dataset.py`, `split_evaluation.py` |
| Preprocessing and metadata | `normalise_documents.py`, `normalise_documents_v2.py`, `extract_metadata.py` |
| Chunking experiments and validation | `chunk_documents.py`, `recursive_chunk_documents.py`, `structure_chunk_documents.py`, `validate_chunks.py` |
| Dense embedding and indexing | `embed_documents.py`, `validate_embeddings.py` |
| Retrieval | [semantic_search.py](semantic_search.py), [keyword_search.py](keyword_search.py), [hybrid_search.py](hybrid_search.py) |
| Cross-encoder | [reranker.py](reranker.py) |
| Local generation and budgeting | [local_llm.py](local_llm.py) |
| Evidence selection and orchestration | [rag_engine.py](rag_engine.py) |
| Citation support diagnostics | [citation_audit.py](citation_audit.py), [evaluate_nli_citations.py](evaluate_nli_citations.py) (experimental) |
| Service and UI | [enterprise_api.py](enterprise_api.py), [frontend_client.py](frontend_client.py), [frontend_app.py](frontend_app.py) |
| Monitoring and launcher | [service_monitor.py](service_monitor.py), [run_enterprise_app.py](run_enterprise_app.py), [local_deploy.py](local_deploy.py) |
| Evaluation | [evaluate_rag_development.py](evaluate_rag_development.py), [evaluate_final_rag.py](evaluate_final_rag.py) |

## 5. Search and answer execution

1. The API validates the JSON payload and optional document filters.
2. The retrieval system performs dense and lexical search; reciprocal rank
   fusion combines rankings without treating their raw scores as comparable.
3. A cross-encoder rescores query/passage pairs and sorts the candidates.
4. Search requests return ranked evidence, metadata and latency.
5. Answer requests instead select evidence conservatively, deduplicate
   overlapping material, and check exact prompt token counts against
   the prompt and total context budgets.
6. The local generator emits grammar-constrained structured output;
   reference labels are checked against the actual selected evidence.
7. The API maps citations to source passages, attaches advisory exact
   excerpts, and returns the answer, claims, insufficiency flag, sources
   and latency. Structural validity and attribution are not proof of truth.

### Frozen evaluation configuration

| Parameter | Baseline |
|---|---:|
| Dense and lexical retrieval depth | 20 each |
| RRF smoothing constant; weights | 60; 1.0 each |
| Reranking candidate depth | 20 |
| Reranker batch size | 1 |
| Maximum evidence chunks | 5 |
| Prompt token budget | 1,536 |
| Total model context | 4,096 |
| Maximum generated tokens | 256 |
| CPU threads; LLM batch size | 8; 256 |
| Temperature; seed | 0.0; 42 |
| Score threshold | Disabled |

The frozen held-out evaluation uses explicit configuration, rather than
assuming every standalone RAGConfig default is identical. The exact
manifest and hashes remain local. The held-out assessment is historical:
do not rerun it for parameter selection.

## 6. Service contracts

| Route | Purpose |
|---|---|
| GET /health | Readiness and engine busy state |
| GET /metrics | Process-local outcomes, latency and runtime counters |
| POST /v1/search | Ranked passages; query, top_k, optional document_id and document_type |
| POST /v1/answer | Structured answer, claims, references, advisory excerpts; question and optional filters |

Example search after starting the prepared application:

```bash
curl -s http://127.0.0.1:8000/v1/search   -H 'Content-Type: application/json'   -d '{"query":"What are the model deployment requirements?","top_k":5}'
```

Interactive schema: http://127.0.0.1:8000/docs.

## 7. Reliability, privacy and review boundaries

- Pinned model weights, fingerprints, corpus/index validation, dependency
  locks and recoverable embedding batches support reproducibility.
- Input, token budget, result accounting and citation ID validation
  guard software contracts. They do not ensure semantic correctness.
- The exact-span auditor is advisory. The experimental NLI pilot is
  not a production verification gate and is not part of the default API path.
- Monitoring is process-local and bounded; counters reset on restart.
  No raw questions, answers or source text are recorded by the monitoring
  counters. Raw benchmark artifacts and model/index files remain Git-ignored.
- Loopback exposure, one worker and controlled local resources are
  intentional. Authentication, document ACL enforcement, HTTPS, concurrent
  load validation and hardened public deployment are not implemented.
- Retrieved text is untrusted; reserved marker checks are limited defenses,
  not complete prompt injection mitigation.

## 8. Evaluation and operational boundaries

The final held-out baseline was frozen at checkpoint 20 and evaluated
once on 18 reserved questions. At most 20 returned reranked chunks were
used for distinct-document metrics. Retrieval hit rate was 94.4%, macro
document recall 90.5%, and 17/18 responses were structurally valid.
The provisional review found only 5 fully correct answers out of 18,
and 12 fully supported generated claims out of 23. The sequential warm
median end-to-end latency was 11.98 seconds, including all attempts.
For definitions, limitations and full results, see
[FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md).

The local deployment passed real loopback HTTP smoke tests and all
565 distinct automated tests at checkpoint 21. This checkpoint only
adds documentation. It does not repeat those tests, claim code coverage,
certify factual accuracy, or validate installation on another machine.

Ready-to-run setup and recovery instructions:
[README.md](README.md), [DEPLOYMENT_REPORT.md](DEPLOYMENT_REPORT.md).
