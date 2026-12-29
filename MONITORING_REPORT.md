# Enterprise RAG — Local Monitoring & Observability Report

Date: 29 December 2026

Checkpoint: 19 — Step 33, monitoring and observability

Previous checkpoint: 3c7f696

## Scope

A bounded in-memory collector now measures the two fixed inference POST routes.
The GET /metrics endpoint publishes a process-local snapshot and the Streamlit
System monitoring mode presents request totals, successful latency distributions,
request outcomes, model readiness and memory diagnostics. No new package or
model is installed, and the existing retrieval/generation defaults are unchanged.

## Metrics and boundaries

| Measurement | Interpretation |
|---|---|
| Started, completed, active | Monitored HTTP request accounting |
| Success, client error, unavailable, server error, other, aborted | HTTP outcome buckets; HTTP 503 classified as unavailable |
| Lifetime mean and maximum | Successful HTTP request elapsed time |
| Recent p50 and p95 | Nearest-rank percentiles of up to 100 successful requests per route |
| Component mean durations | Allowlisted timing values returned by the existing engine |
| Insufficient evidence / generation skipped | Model output diagnostics, not factuality scores |
| Peak RSS | Peak backend process memory, not current RSS or total system memory |
| Process CPU time | Cumulative process CPU seconds, not CPU utilisation percentage |
| Recent events | Up to 50 completed request metadata records |

The collector holds a thread lock for counter updates and snapshot copies.
It tracks HTTP concurrency, which may exceed the single-inference worker
capacity; unavailable requests are counted, not queued as model work.
The timing interval begins at monitored ASGI ingress and ends when response
transmission completes; it is not the same as model-only inference time.
Health, metrics polling, unknown routes and rejected host headers are not counted.
A request that does not complete response transmission is recorded as aborted,
unless an unhandled exception occurred before response headers (server error).

## Privacy

The observation schema is an explicit fixed allowlist: server-generated request
ID, fixed route, HTTP status/outcome, elapsed time and completion timestamp.
Question text, request bodies, raw URLs, document IDs, source passages, model
prompts, client IPs, user-provided identifiers and exception messages are not
collected. Each tracked response receives a generated X-Request-ID header.
The launcher disables Uvicorn access logs and uses loopback-only service binding.
Metrics are memory-resident and reset on API process restart; only the explicit
verification workflow saves an aggregate local smoke artifact. This does not
replace authentication, enterprise audit controls, or a persistent monitoring
platform.

## Verification

| Suite | Passed |
|---|---:|
| Prior project regression | 478/478 |
| Monitoring backend and client | 19/19 |
| Evaluator and advisory audit | 37/37 |
| Streamlit interaction | 9/9 |
| Total distinct automated tests | 543/543 |

The first monitoring UI run encountered a 15-second AppTest timeout. The
small monitoring tables now use native text widgets rather than dataframe
serialization, and UI test startup limits are 60 seconds. No assertions were
removed.

Tests cover bounded history, percentile calculations, concurrency accounting,
privacy, normal and rejected requests, server failures, aborted responses,
host filtering, independent snapshots, client validation and dashboard refresh.

The following data come from the actual localhost verification: one development
search, one development answer and one invalid request. The invalid request
exercises real input validation without invoking another inference.

| Smoke metric | Result |
|---|---:|
| Successful search requests | 1 |
| Rejected search inputs | 1 |
| Successful answer requests | 1 |
| Active requests after smoke | 0 |
| Successful search mean | 1,688.92 ms |
| Successful answer mean | 9,371.01 ms |
| Peak backend RSS | 2,973.23 MiB |
| Frontend HTTP status | 200 |

Smoke run ID: `20261229T125048936429Z`

Artifact: `data/evaluation/frontend_runs/20261229T125048936429Z/monitoring_smoke_report.json`
SHA-256: `f3ac2981882739b0e6712dfb5d8e205448a07204d6b98dfcc3e7c7f544cd552d`

These are diagnostic single-request measurements, not a latency, throughput,
memory-capacity or factuality benchmark. The held-out evaluation set remains
untouched.

## Reproduction

```bash
python -m unittest test_service_monitor test_monitoring_client -v
data/environment/streamlit_venv/bin/python -m unittest monitoring_ui_tests -v
python run_enterprise_app.py --verify-only
python run_enterprise_app.py
```

Open http://127.0.0.1:8501 and select System monitoring in the sidebar.
Use Refresh snapshot to inspect current counts; no background polling is needed.
The local endpoint is http://127.0.0.1:8000/metrics. Do not expose the services on
public or LAN interfaces. Deployment hardening and factuality/held-out evaluation
remain subsequent milestones.
