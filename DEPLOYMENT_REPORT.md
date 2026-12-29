# Enterprise RAG — Prepared Local Deployment Report

Date: 29 December 2026

Checkpoint: 20 — Step 34, prepared local deployment

Previous checkpoint: c2c1db6

## Scope

A prepared Intel macOS installation of the complete enterprise RAG application
can now be launched without manually opening two terminals or activating either
virtual environment. The executable start_enterprise.command is a Finder-friendly
foreground launcher. The local_deploy.py interface supplies doctor, status,
launch and verify actions, reusing the tested backend and Streamlit supervisor.

This milestone validates the existing prepared installation, not a fresh clone,
a packaged native binary, a background daemon, a multi-user service or a
production/cloud deployment.

## Preflight

| Check | Verified result |
|---|---|
| Core Python | 3.12.10 |
| Frontend Python | 3.12.10 |
| Platform | Darwin x86_64 |
| Core locked distributions | 56 |
| Frontend locked distributions | 33 |
| Dependency compatibility | Both pip checks passed |
| Pinned GGUF SHA-256 | 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e |
| GGUF file bytes | 1117320736 |
| Prepared vector storage directory | Present |
| Frontend binding | 127.0.0.1:8501 |
| Backend binding in launcher | 127.0.0.1:8000 |

Preflight verifies exact pip-freeze locks, interpreter environment identity,
the pinned GGUF magic and full checksum, a nonempty vector storage directory,
and the Streamlit loopback/telemetry settings. It does not rebuild indexes,
install packages or retrieve models. Vector directory presence alone does not
validate its contents; the live verification loads the real retrieval engines
and performs both search and generation.

## Usage

From the project root, without activating a shell environment:

```bash
.venv/bin/python local_deploy.py doctor
.venv/bin/python local_deploy.py status
.venv/bin/python local_deploy.py launch
.venv/bin/python local_deploy.py verify
```

Alternatively, double-click start_enterprise.command in Finder or run
./start_enterprise.command. The executable changes to the project directory
and uses the pinned core interpreter. Launch opens the browser at
http://127.0.0.1:8501. Keep the Terminal open and press Control-C to shut down
both processes. Status reports current local connection health without opening
the model. Verify runs the existing real loopback smoke and shuts down both
services automatically.

## Validation

| Suite | Passed |
|---|---:|
| Prior regression tests | 497/497 |
| Deployment preflight tests | 13/13 |
| Evaluator and advisory audit tests | 37/37 |
| Streamlit interface tests | 9/9 |
| Total distinct automated tests | 556/556 |
| Real prepared local deployment smoke | Passed |

Verification confirms dependency locks and the GGUF checksum, readiness,
real ranked retrieval, real generated answer, frontend HTTP response,
monitoring validation, and clean shutdown. Neither the raw corpus nor the
held-out evaluation questions are used by the deployment smoke beyond the
already prepared development indexes and development-only question.

Deployment run: `20261229T125714488632Z`

Local aggregate report: `data/evaluation/deployment_runs/20261229T125714488632Z/deployment_report.json`
SHA-256: `2ae55b87da2b269c1b2b0f654b91fec0ed33266a8b7da1c8f5c2f949686cb849`

Underlying new smoke artifact: `data/evaluation/frontend_runs/20261229T125652063362Z/monitoring_smoke_report.json`
SHA-256: `bf1fec650ac64c8185c49501d14b1576912f40dadb3494d0f5e5312b0d45797b`

## Operating boundaries and recovery

- If a port is occupied, stop the existing launcher first; the deployment
  does not kill arbitrary processes or start a second inference engine.
- If a lock mismatch is found, inspect the existing environment; do not
  silently upgrade or downgrade packages.
- If the model or index is missing, follow the README and earlier technical
  reports for reconstruction and integrity checks.
- If startup fails, inspect the local backend and frontend logs in the
  corresponding data/evaluation/frontend_runs directory.
- A new clone still requires the original datasets, prepared indexes,
  locally available model artifacts and the tested native AI environment.
  Cross-platform compatibility and clean-room reproduction remain unproven.
- No authentication or authorisation, external deployment, service manager,
  concurrent load capacity, semantic answer validity or production security
  claim is made.

All network-facing services remain restricted to loopback; no paid service or
additional package was required for this milestone.
