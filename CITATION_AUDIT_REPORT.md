# Enterprise RAG — Advisory Citation Audit Report

Date: 29 December 2026
Checkpoint: 16 — citation audit implementation and development experiments
Previous checkpoint: 7a7360b

## Executive summary

The system already validates that generated citation labels reference actual selected
evidence. This milestone implements a reusable advisory citation audit that returns
exact, offset-checked evidence excerpts and optional natural-language inference
(NLI) review signals. It does not change an answer, remove citations, or assert that
the model has verified a claim.

Three experiments compared same-model structured judgment, independent
whole-passage NLI, and shorter exact-span NLI. The shorter-span approach improved
selected example support detection while still producing a known false-support
result. Automatic factuality gating is therefore not justified. The production RAG
configuration remains frozen at the checkpoint-15 baseline. Held-out evaluation
remains pending.

## Data and experiment boundaries

- Starting point: 41 valid structured answers in the 43-question development
  baseline, containing 111 individual claim-to-citation links.
- 20 intentionally selected real pairs received provisional assistant-reviewed
  reference labels: 8 supported, 5 partially supported, 7 insufficient.
- Four counterfactual controls deliberately alter material facts in real claims
  and retain the original cited passage.
- Pair-level support is not answer completeness, answer relevance or global truth.
  A partially supporting citation may contribute legitimately to a multipart claim.
- The examples are not a representative or independently adjudicated accuracy
  dataset. The same examples were reused for diagnostic method selection.
- No held-out questions, gold answers or expected document IDs were supplied to
  either verifier. The first judge received the question for context only; the NLI
  classifiers did not receive it.

## Experiment 1 — Same-model structured citation judgment

The local Qwen generator was reused with a separate prompt, schema-constrained
output and exact quotation validation. The verifier distinguishes supported,
partially supported, contradicted and insufficient-evidence claims; malformed
judgments and fabricated quotes are marked review_required.

| Metric | Result |
|---|---:|
| Real pair exact label agreement | 0/20 (0.0%) |
| Real valid judgments | 13/20 |
| Real review-required outputs | 7/20 |
| Real false-support judgments | 1/12 non-supported references |
| Synthetic contradiction agreement | 3/4 |
| Valid literal quotes across both groups | 16/24 |
| Baseline citation links with absent numeric tokens | 20/111 |
| Total pilot runtime | 172.40 s |

The model repeatedly gave contradiction judgments when the cited passage directly
supported the claim, and sometimes confused the claim's numbers. Literal
quotation membership did not reliably establish semantic support. This method is
not integrated into the production engine.

## Experiment 2 — Independent local NLI classifier

Model: `cross-encoder/nli-MiniLM2-L6-H768` (Apache-2.0 model card)
Revision: `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`
Weights SHA-256: `ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35`

Source: https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/tree/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d

The safetensors weights were downloaded from the pinned revision, verified
against the published SHA-256, and loaded using the existing PyTorch,
Transformers and safetensors environment (2.2.2, 4.46.3 and 0.8.0 respectively).
Metadata files were locally hashed. Remote model code is disabled.
The model is an experimental fourth local model, not part of default answer
generation. Only local CPU inference is used. No new dependencies or paid API
access were required.

Inputs: title plus cited passage as premise, generated claim as hypothesis.
Pairs exceeding 512 tokens are not silently truncated. For three-way agreement
only, provisional partial and insufficient labels are mapped to neutral.
Classification scores are not calibrated probabilities of truth.

| Metric | Result |
|---|---:|
| Runtime sanity pairs correctly classified | 3/3 |
| Real three-way label agreement | 11/20 (55.0%) |
| Real supported examples recognised | 0/8 |
| Synthetic contradiction agreement | 1/4 |
| Baseline links scored | 111/111 |
| Whole-passage labels (neutral / contradiction / entailment) | 88 / 20 / 3 |
| Mean per-link inference/diagnostic time | 58.62 ms |
| Pilot runtime after download | 8.48 s |

The model returned no entailment predictions on the selected real examples.
A low false-support count is not evidence of reliability when support recall
is zero. Whole-passage classification is not a reliable verification gate.

## Experiment 3 — Exact short evidence spans

The reusable `CitationAudit` module ranks up to three nonredundant contiguous
spans by lexical and quantity-token overlap. Each excerpt is an exact slice
of the original cited chunk, with validated start/end character offsets. An
injected classifier can score each excerpt. High entailment and contradiction
signals together are marked competing_signals. The title is metadata, not
part of the span premise. Lexical-only operation does not require an NLI model.

| Metric | Result |
|---|---:|
| Baseline links audited | 111/111 |
| Exact baseline evidence spans | 331 |
| Span classifier runtime/error review flags | 0 |
| Total span pilot runtime | 10.02 s |
| At 0.80 with quantity guard: support candidates | 18/111 |
| At 0.80 with quantity guard: review required | 90/111 |
| At 0.80 with quantity guard: contradiction candidates | 3/111 |

The 111 links as a whole do not have independently adjudicated support labels.
These candidate counts are not corpus-wide accuracy measurements.

| Score threshold (quantity guard) | Real true support | Real false support | Synthetic false support |
|---|---:|---:|---:|
| 0.50 | 6/8 | 0/12 | 1/4 |
| 0.70 | 5/8 | 0/12 | 1/4 |
| 0.80 | 4/8 | 0/12 | 1/4 |
| 0.90 | 4/8 | 0/12 | 1/4 |
| 0.95 | 2/8 | 0/12 | 0/4 |

Short spans recover useful support signals that whole-passage classification
missed. The most instructive control changes the current 120-second handshake
TTL to the previous 180-second value. A source span contains both numbers
because it describes the policy change. The NLI classifier incorrectly
accepted the old value as current at a score of 0.912. The quantity guard
cannot distinguish the temporal relationship because both tokens are present.

The highest tested threshold eliminated false support on these four controls
but retained only two of eight supported real examples. This tradeoff on a
small selected calibration sample does not justify deploying a strict gate.

## Engineering decision and reusable API

Keep the checkpoint-15 RAG configuration unchanged. No automatic answer
rejection, citation removal, verification badge, or threshold-based assertion
of truth is enabled. Present the original answer, all citations, exact source
excerpts and explicit advisory review status in the application. A confidence
score or exact quotation alone does not constitute a factuality guarantee.

For an existing structured response:

```python
from rag_engine import RAGEngine
from citation_audit import CitationAudit

with RAGEngine() as engine:
    result = engine.answer("What are the model deployment requirements?")
audit = CitationAudit().audit_response(result)
```

The lexical-only audit preserves the original response and provides source
excerpts for traceability. Optional experimental NLI scoring uses an explicit
injected scorer; the default audit does not load model weights and does not
claim semantic entailment. An application should keep the audit separate from
the answer and show review signals rather than suppressing unverified claims.

Remaining limitations: weak generation completeness, retrieval misses,
scope/number ambiguity, cross-passage reasoning, uncalibrated NLI scores,
same-sample experimentation, and limited independent labels. Final held-out
evaluation and independent factuality review remain separate tasks.

## Reproduction and integrity

From the existing project virtual environment:

```bash
python verify_rag_citations.py --self-test
python evaluate_nli_citations.py --self-test
python citation_audit.py --self-test
python verify_rag_citations.py
python evaluate_nli_citations.py
python citation_audit.py
```

The scripts pin the reviewed earlier run paths and checksums; a newly generated
report needs explicit provenance/configuration review before altering those
pins. First-run model download is required for NLI only. Re-running the local
span pilot reuses verified existing model files.

| Artifact | SHA-256 |
|---|---|
| Same-model pilot results | d1f92b8321e3e18a27168f65f64190cade30efc38fc62125a91bac9f851e9ddb |
| Whole-passage NLI results | c1085c3e423647dc30829ad0f1bbb5f42e72d9f3422a1b44c67d007b56b40341 |
| Span audit results | 132c27a56c0f577ed86f224a7f91e5b78e2206655abd03e5f5818abde384d09e |

The three pilot modules contain 9, 7 and 9 unit tests respectively (25).
Together with the 445 project regression tests and 12 development evaluator
tests, checkpoint preparation verifies 482 tests. Raw question/citation data,
model weights and generated results remain local and Git-ignored.

Next: build the application service with source provenance and advisory excerpts,
then complete final frozen-configuration evaluation and deployment verification.
