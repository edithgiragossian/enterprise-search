# Enterprise RAG — Local FastAPI Backend Report

Date: 29 December 2026
Checkpoint: 17 — Step 31, local application API
Previous checkpoint: a296ddc

## Scope and architecture

The local service reuses the existing RAG engine, retrieval configuration and
advisory citation audit. It does not change model weights, retrieval parameters,
generation defaults or evaluation dataset partitions.

```text
Local client
    HTTP / JSON
FastAPI request validation and response projection
    Single active inference (busy requests: 503)
Dedicated worker thread
    RAGEngine (persistent retrieval indexes + local generation)
    CitationAudit (lexical exact excerpts only)
```

| Route | Method | Purpose |
|---|---|---|
| /health | GET | Engine readiness, busy state and initialisation time |
| /v1/search | POST | Ranked evidence with document metadata and offsets |
| /v1/answer | POST | Structured grounded answer, claims, cited sources and advisory excerpts |
| /docs | GET | Interactive OpenAPI contract |

The API rejects out-of-range requests, unknown fields, oversized POST bodies
and untrusted host headers. Responses omit internal file paths and raw prompts.
Local logs provide exception classes and stack-function locations, not raw
document text or exception messages. This is not an authenticated service.

## Resource lifecycle correction

The initial 17 simulated contract tests passed, but the real-model search
returned HTTP 500 after health succeeded. A SQLite-backed regression fixture
reproduced that failure under the original architecture. The revised service
creates, uses and closes the local engine on a dedicated single worker thread.
The concurrency lock is acquired before scheduling inference; overlapping
requests are rejected rather than queued on the model worker. The original
real exception message was not captured, so its specific cause is not proven,
but the corrected real-model smoke test subsequently passed.

## Dependency preservation

The installer constrained existing package versions, added only the five API
dependencies listed below, verified that no prior version changed, and ran
`pip check`. The final freeze is recorded in requirements.txt.

| Added dependency | Installed version |
|---|---|
| annotated-doc | 0.0.7 |
| click | 8.5.1 |
| fastapi | 0.141.1 |
| starlette | 1.11.2 |
| uvicorn | 0.52.1 |

The existing HTTPX-based TestClient works but emits a Starlette deprecation
warning. Dependency migration is deferred to avoid unnecessary changes to
the existing AI environment.

## Verification

| Suite | Passed |
|---|---:|
| Prior project regression | 445/445 |
| API contracts and thread lifecycle | 18/18 |
| Evaluator and citation-audit unit tests | 37/37 |
| Total automated unit/regression tests | 500/500 |
| Real-model API smoke test | Passed |

The smoke test loaded one engine, used an existing development question, and
verified health, search accounting, answer structure, source references,
exact excerpt offsets and invalid-input rejection.

| Smoke measurement | Result |
|---|---:|
| Ranked search results | 5 |
| Answer claims | 1 |
| Selected answer sources | 5 |
| Engine initialisation | 7,445.35 ms |
| Search API processing | 1,465.18 ms |
| Answer API processing | 9,250.27 ms |
| Full smoke run | 18.45 s |

Run ID: `20261229T121410886166Z`

Local smoke report: `data/evaluation/api_smoke_runs/20261229T121410886166Z/api_smoke_report.json`
SHA-256: `a1a72830de08325ab227bc9d548cf93c3e418826a90c860115a776a5e690e14a`

These measurements are from a single smoke run, not a workload benchmark.
The smoke test uses TestClient without network binding, so it does not
establish Uvicorn network throughput, semantic answer accuracy, or factual
citation support. Held-out questions remain untouched.

## Reproduction

```bash
python -m unittest test_enterprise_api -v
python smoke_enterprise_api.py
python -m uvicorn enterprise_api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs locally after the server has started.
Use one worker; do not bind to a LAN or public interface. Authentication,
authorisation, production data controls, load testing and deployment
hardening remain future work. Source excerpts are advisory only.
The next application milestone is a local Streamlit interface.
