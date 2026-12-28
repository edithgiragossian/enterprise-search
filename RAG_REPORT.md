# Enterprise RAG — Technical Implementation Report

## 1. Executive Summary

This report documents the intermediate implementation of the
Enterprise Retrieval-Augmented Generation (RAG) system.

The system combines hybrid retrieval, cross-encoder reranking,
token-aware evidence selection and grammar-constrained local
language model generation.

Report date: 28 December 2026
Milestone: Step 25.5
Git checkpoint: 14
Implementation status: Intermediate integration validated

## 2. Engineering Objectives

- Generate answers grounded in enterprise documents.
- Preserve document and passage provenance.
- Enforce model context-window limits.
- Produce machine-readable structured responses.
- Reject invalid evidence references.
- Handle insufficient evidence explicitly.
- Operate locally without paid APIs.
- Maintain reproducible automated testing.

## 3. System Architecture

    User Question
         |
    Semantic Search + BM25
         |
    Reciprocal Rank Fusion
         |
    Cross-Encoder Reranking
         |
    Evidence Validation
         |
    Deduplication and Context Selection
         |
    Token Budget Validation
         |
    Grounded Structured Prompt
         |
    Grammar-Constrained Local LLM
         |
    Structured Response Validation
         |
    Citation Formatting
         |
    Grounded Answer

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12.10 |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector storage | Qdrant local |
| Keyword retrieval | BM25 and SQLite |
| Hybrid retrieval | Weighted RRF |
| Reranking | ms-marco-MiniLM-L6-v2 |
| Local LLM | Qwen2.5-1.5B-Instruct |
| Quantisation | Q4_K_M GGUF |
| Inference runtime | llama-cpp-python 0.3.16 |
| Structured generation | JSON schema and grammar |
| Testing | Python unittest |

## 5. Dataset

The development corpus uses EnterpriseRAG-Bench v1.0.0.

| Metric | Value |
|---|---:|
| Source | Confluence |
| Development documents | 1,000 |
| Indexed chunks | 11,999 |
| Embedding dimensions | 384 |
| Baseline chunk size | 256 tokens |
| Baseline overlap | 50 tokens |
| Development questions | 43 |
| Held-out test questions | 18 |

The corpus is an evidence-enriched development subset.
Results must not be interpreted as official full-dataset
EnterpriseRAG-Bench leaderboard results.

## 6. RAG Configuration

| Parameter | Value |
|---|---:|
| Semantic candidate depth | 20 |
| Keyword candidate depth | 20 |
| Reranking candidate depth | 20 |
| Maximum evidence passages | 5 |
| Maximum prompt tokens | 1,536 |
| Runtime context window | 4,096 |
| Structured completion budget | 256 |
| CPU threads | 8 |
| Temperature | 0.0 |
| Random seed | 42 |

These settings are provisional engineering defaults.
They have not been optimised against labelled retrieval
or answer-quality evaluation results.

## 7. Evidence Validation

Evidence records are validated before context construction.

Validation includes:

- Required metadata fields.
- Valid document and chunk identifiers.
- Finite retrieval scores.
- Consistent ranking order.
- Valid character offsets.
- Exact passage character lengths.
- Consistent document metadata.
- Consistent overlapping source text.

Invalid evidence is rejected rather than silently accepted.

## 8. Evidence Selection

The context builder uses ranked conservative selection.

Implemented behaviour includes:

- Duplicate chunk detection.
- Duplicate passage detection.
- Contained passage removal.
- Overlapping character accounting.
- Evidence limit enforcement.
- Optional relevance threshold.
- Backfilling after rejected candidates.
- Preservation of original source metadata.

Multiple passages remain enabled by default to support
multi-document questions and conflicting evidence.

## 9. Token-Aware Context Construction

Context construction uses the local model tokenizer rather
than approximate word or character counts.

The budget includes:

- System instructions.
- User question.
- Evidence labels.
- Document titles.
- Source information.
- Passage content.
- Reserved completion tokens.

Oversized candidates can be rejected while smaller candidates
are considered for inclusion.

The final prompt must satisfy both the configured prompt limit
and the model runtime context window.

## 10. Grounded Prompt Engineering

The grounded prompt instructs the model to:

- Use only supplied evidence.
- Treat retrieved documents as untrusted data.
- Ignore instructions embedded in evidence.
- Cite supporting passages.
- Preserve important scope, dates and quantities.
- Identify conflicting information.
- Avoid completing truncated source passages.
- Report unsupported information.

Prompt instructions reduce some risks but do not guarantee
factual correctness or prompt-injection resistance.

## 11. Structured Generation

The local inference engine supports grammar-constrained JSON
generation using the existing llama-cpp-python runtime.

The structured RAG response contains:

    {
      "claims": [
        {
          "text": "A supported factual claim.",
          "references": ["E1"]
        }
      ],
      "insufficient_evidence": false
    }

Evidence references are dynamically restricted to labels
available in the selected context.

Structured generation improves response consistency and
enables deterministic application-level validation.

## 12. Response Validation

Implemented safeguards include:

- JSON parsing and schema validation.
- Invalid reference rejection.
- Empty reference rejection.
- Duplicate reference rejection.
- Duplicate claim rejection.
- Invalid claim text rejection.
- Truncated structured response rejection.
- Generation failure handling.
- Insufficient-evidence handling.
- Automatic citation formatting.

When no evidence is selected, generation can be skipped.

These safeguards validate response structure and reference
membership. They do not establish semantic entailment.

## 13. Citation Architecture

Selected passages receive sequential evidence labels:

    E1, E2, E3, E4, E5

Each label maps to a selected passage with its original
document identifier, chunk identifier and source metadata.

The application formats validated references as citations:

    Supported claim. [E1]

A valid evidence label is not necessarily a faithful citation.
Semantic citation verification remains a future milestone.

## 14. Local Model Integrity

Model: Qwen2.5-1.5B-Instruct

Quantisation: Q4_K_M

Pinned model revision:

    a615a81362316d7b9f5a7a9c4313adfdf9b54588

Model SHA-256:

    6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e

Inference runtime: llama-cpp-python 0.3.16

The existing verified CPU inference configuration is retained.

## 15. Enterprise Integration Experiments

### 15.1 Broad Deployment Question

Question:

    What are the model deployment requirements?

| Experiment | Generation latency |
|---|---:|
| Original prompt, 128-token budget | 9.77 s |
| Original prompt, 256-token budget | 13.85 s |
| Few-shot prompt | 14.51 s |
| Structured generation | 7.11 s |

The original approaches failed to produce reliable citations.

Structured generation produced a valid evidence reference
and completed naturally, but omitted important requirements
that were present in the selected passages.

The shorter structured answer contributed to lower latency.
These experiments do not establish that structured generation
is inherently faster.

### 15.2 Targeted Rollback Question

Question:

    What is the minimum rollback availability period
    for Private model deployments?

The relevant source specifies a minimum rollback availability
period of 30 days unless the contract specifies otherwise.

The correct passage ranked first in semantic retrieval,
BM25 retrieval, hybrid fusion and cross-encoder reranking.

With multiple evidence passages, the model returned the
correct numerical value but attributed it to unsupported
evidence references.

The contractual exception was omitted.

### 15.3 Isolated Evidence Experiment

The same question was repeated using only the highest-ranked
passage as a controlled diagnostic experiment.

Actual answer:

    The minimum rollback availability period for Private
    model deployments is 30 days. [E1]

The numerical value and citation attribution were correct.

The contractual exception was still omitted.

| Metric | Multiple passages | Single passage |
|---|---:|---:|
| Selected passages | 5 | 1 |
| Completion tokens | 56 | 38 |
| RAG processing latency | 8.73 s | 3.80 s |
| Reference validity | 100% | 100% |
| Observed citation support | 0/3 | 1/1 |
| Contractual exception preserved | No | No |

The isolated experiment reduced observed RAG processing
latency by approximately 56.4%.

This measurement excludes retrieval and model initialisation.

The single-passage run used 444 prompt tokens and 38
completion tokens, with a total of 482 tokens.

Peak process memory was approximately 2.75 GiB.

These are individual diagnostic experiments, not statistically
representative system-wide accuracy or latency benchmarks.

## 16. Engineering Decisions

### 16.1 Retain Multiple-Passage Retrieval

Restricting the entire system to one passage could reduce
answer completeness and multi-document reasoning capability.

Single-passage retrieval remains a diagnostic experiment,
not the permanent production configuration.

### 16.2 Retain Structured Generation

Grammar-constrained generation provides reliable output
structure and enables independent application validation.

It does not guarantee factual accuracy.

### 16.3 Separate Citation Validity from Faithfulness

Reference validity checks whether a cited label exists.

Citation faithfulness checks whether the referenced passage
actually supports the associated factual claim.

Both properties must be evaluated independently.

### 16.4 Preserve the Local Inference Baseline

The current lightweight model is retained for reproducible
CPU-based development.

Potential model upgrades will be evaluated against quality,
latency, memory consumption and local hardware constraints.

## 17. Automated Testing

Full regression command:

    python -m unittest discover -s . -p "test_*.py" -v

| Test suite | Passed |
|---|---:|
| Semantic search | 20 |
| BM25 keyword search | 45 |
| Hybrid retrieval | 51 |
| Cross-encoder reranking | 43 |
| Local LLM inference | 110 |
| RAG engine | 144 |
| Total | 413 |

Regression result:

    Ran 413 tests in 52.008s

    OK

Failures: 0
Errors: 0
Success rate: 100%

The previous checkpoint contained 253 automated tests.

New automated tests: 160
Test suite growth: 63.2%

## 18. Test Coverage Areas

The current automated suites cover:

- Configuration validation.
- Evidence integrity.
- Ranking consistency.
- Duplicate detection.
- Source overlap validation.
- Context budget boundaries.
- Prompt construction.
- Evidence label mapping.
- Dynamic JSON schemas.
- Structured output validation.
- Invalid reference rejection.
- Generation failure propagation.
- Truncation protection.
- Resource lifecycle management.
- Real local model inference.
- Regression compatibility.

Passing these tests establishes correctness against the
implemented test cases, not universal software correctness
or factual answer accuracy.

## 19. Security Considerations

Current safeguards include:

- Local model execution.
- Model checksum verification.
- Pinned model revision.
- Input validation.
- Reserved control marker rejection.
- Untrusted evidence instructions.
- Structured response validation.
- Explicit context limits.
- Read-only keyword retrieval.

Remaining security work includes adversarial prompt-injection
evaluation, API security and deployment hardening.

The system must not yet be described as production-secure.

## 20. Hardware Environment

| Component | Specification |
|---|---|
| Computer | Intel iMac 27-inch, 2020 |
| Processor | Intel Core i7-10700K |
| Physical CPU cores | 8 |
| Logical CPU cores | 16 |
| Memory | 32 GB |
| GPU | AMD Radeon Pro 5500 XT |
| Operating system | macOS Sonoma 14.6.1 |
| Architecture | x86_64 |
| Inference baseline | CPU |

Metal kernel diagnostic messages were observed during model
initialisation but did not prevent successful regression tests.

## 21. Known Limitations

- Incomplete utilisation of relevant evidence.
- Incorrect semantic citation attribution.
- Omission of important contractual qualifications.
- Potential sensitivity to competing evidence passages.
- Fixed-token chunks may contain incomplete sentences.
- Relevance thresholds remain uncalibrated.
- No comprehensive labelled factuality evaluation yet.
- No production-scale concurrent RAG benchmark yet.
- No complete adversarial security evaluation yet.
- Development corpus is smaller than the full benchmark.

## 22. Future Work

Remaining work includes:

- Complete RAG orchestration.
- Standardised response interfaces.
- Semantic citation verification.
- Insufficient-evidence evaluation.
- Claim-level factuality assessment.
- Answer completeness evaluation.
- Labelled retrieval benchmarking.
- End-to-end latency measurement.
- P50, P95 and P99 latency analysis.
- FastAPI integration.
- Streamlit interface.
- Monitoring and observability.
- Local deployment documentation.

## 23. Reproducibility and Cost

The current implementation uses locally stored documents,
locally executed retrieval models and local LLM inference.

No paid inference APIs or cloud subscriptions are required.

Additional software and API expenditure: AUD 0.

Electricity and existing hardware ownership costs are excluded.

## 24. Conclusion

The intermediate enterprise RAG implementation successfully
integrates advanced retrieval, evidence selection, token-aware
context construction and grammar-constrained local generation.

All 413 automated regression tests passed.

Real enterprise experiments demonstrated that structurally
valid answers and citations can still contain omissions and
incorrect evidence attribution.

These limitations are explicitly documented and will guide
the subsequent citation, factuality and evaluation milestones.

The current checkpoint represents a validated engineering
foundation rather than a fully evaluated production RAG system.
