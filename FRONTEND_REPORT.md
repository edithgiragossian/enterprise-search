# Enterprise RAG — Local Streamlit Frontend Report

Date: 29 December 2026

Checkpoint: 18 — Step 32, local frontend

Previous checkpoint: 38b20aa

## Scope and architecture

The Streamlit interface provides two modes over the existing FastAPI contract:
ranked document search and a generated answer with structured claims. Users can
filter by document type and document ID, choose a search depth, inspect exact
source text and metadata, and review citations and excerpt offsets. The frontend
displays backend readiness, processing time and insufficient-evidence warnings.
It does not change the RAG configuration or model weights.

```text
Browser (localhost:8501)
     Streamlit 1.66.1 (isolated frontend environment)
     Standard-library loopback HTTP client
     FastAPI (localhost:8000, one API worker)
     RAGEngine (embedding, retrieval, reranking, generation)
     Advisory citation excerpts
```

The two processes are started by a single launcher, which waits for each
service, optionally runs the real HTTP smoke test, opens the local page, and
terminates both subprocesses when Control-C is pressed. Existing port use
is rejected; the backend is not started twice. The API still permits one active
inference and has no production authentication or authorisation.

## Dependency isolation

The frontend lives in `data/environment/streamlit_venv`, excluded from Git.
Its 33 frozen package pins are recorded in `requirements-ui.txt`;
the original AI requirements file and installed package versions remain
unchanged. Binary wheels were used for frontend installation. Both environments
pass pip check independently. This allows the frontend to use newer packages
without upgrading the NumPy, PyTorch or other native dependencies of the
working AI engine.

## Interface and data handling

- Search mode: ranked passages, document identifiers, source metadata,
  reranker scores, character offsets and exact passage content.
- AI answer mode: answer, structured claims, cited and uncited selected evidence,
  exact advisory excerpts, quantity-token warnings and latency.
- Client validates response accounting, provenance, reference membership and
  excerpt offsets. It permits only the fixed local API routes, disables proxy
  use and redirects, and bounds the HTTP response size.
- Untrusted question, model and document text is rendered as plain text.
  Static styling does not interpolate retrieved text.
- Failed submissions clear the previous result; backend offline and busy
  states disable submission. Streamlit usage telemetry is disabled.
- Citations identify evidence; excerpts are not proof of semantic support.

## Automated verification

| Suite | Passed |
|---|---:|
| Prior project regression | 463/463 |
| Frontend HTTP client | 15/15 |
| Evaluator and advisory audit | 37/37 |
| Streamlit AppTest interaction | 6/6 |
| Total distinct automated tests | 521/521 |

The frontend interaction tests use mocked API responses to exercise initial
rendering, search and answer submission, offline/busy states and stale-result
clearing. Client tests check requests, validation and malformed evidence.
The real HTTP smoke test checks the actual loaded models via Uvicorn and the
Streamlit server response, without an automated real browser click-through.

| Real loopback smoke measurement | Result |
|---|---:|
| Frontend HTTP response | 200 |
| Ranked search results | 5 |
| Generated claims | 1 |
| Selected answer sources | 5 |
| Engine initialisation | 7,706.19 ms |
| Search API processing | 1,229.74 ms |
| Answer API processing | 8,653.17 ms |

Run ID: `20261229T122717808970Z`

Local smoke report: `data/evaluation/frontend_runs/20261229T122717808970Z/frontend_smoke_report.json`
SHA-256: `78abe6c8ac4693dd14844062e7bcfee4c106e15aaecdddf251c7d44421d67b37`

These are single-run diagnostic timings, not general performance estimates.
The real smoke test used a development question and did not access the
held-out evaluation set. An HTTP 200 and structurally valid answer do not
establish usability across all browsers or answer factuality.

## Reproduction

Activate the existing project .venv. For fresh frontend installation:

```bash
python -m venv data/environment/streamlit_venv
data/environment/streamlit_venv/bin/python -m pip install --only-binary=:all: -r requirements-ui.txt
python -m unittest test_frontend_client -v
data/environment/streamlit_venv/bin/python -m unittest frontend_ui_tests -v
python run_enterprise_app.py --verify
```

Open http://127.0.0.1:8501 and keep the launcher terminal open. Stop with
Control-C. Use `python run_enterprise_app.py` for subsequent normal launches.
Do not expose the frontend or backend on a public or LAN interface. Production
access controls, monitoring, deployment hardening, independent factuality
review and final held-out evaluation remain pending.
