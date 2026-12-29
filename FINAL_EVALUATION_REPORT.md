# Final Held-Out Enterprise RAG Evaluation

Run: 20261229T130447503898Z — **completed_with_errors**
Attempts: 18/18; retrieval successes: 18; valid structured answers: 17.
Generation or retrieval errors: 1.

Configuration: 20 candidates, 5 evidence chunks, 1,536 prompt tokens, 256 completion tokens, no score threshold; frozen development baseline.

## Corpus coverage
- 11999 chunks across 1000 indexed-corpus documents.
- Expected documents absent from chunk file: 0.
- Questions with all expected documents present in chunk file: 18/18.
Chunk-file coverage is not proof of retrievability.

## Retrieval (macro, all attempted questions; errors score zero)
| Distinct document depth | Hit | Recall | Precision@k | MRR | All expected |
|---:|---:|---:|---:|---:|---:|
| 1 | 72.2% | 55.3% | 72.2% | 0.72 | 50.0% |
| 3 | 88.9% | 74.8% | 38.9% | 0.81 | 66.7% |
| 5 | 88.9% | 80.6% | 30.0% | 0.81 | 66.7% |
| 10 | 94.4% | 89.8% | 17.8% | 0.81 | 83.3% |
| 20 | 94.4% | 90.5% | 9.2% | 0.81 | 83.3% |

## Generation and citation diagnostics
| Metric | Result |
|---|---:|
| Valid answers | 17/18 |
| Token F1, all attempts | 37.3% |
| Token F1, valid answers | 39.5% |
| Exact token match, all attempts | 0.0% |
| Strict literal fact recall, all attempts | 0.0% |
| Strict literal fact recall, valid outputs | 0.0% |
| Context expected-document recall, valid answers | 77.5% |
| Cited expected-document recall, valid answers | 62.7% |
| Expected-document citation links | 31/47 |
| Generated claims | 23 |
| Insufficient-evidence flags | 10 |
| No-claim answers | 0 |
| Skipped generations | 0 |

Lexical scores, expected-document overlap and structural citations are not factual accuracy. Provisional semantic review follows below.

## Latency (ms, sequential warm model)
| Stage | N | Mean | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| Retrieval | 18 | 952.36 | 969.94 | 1,345.11 | 1,345.11 |
| Context + generation | 17 | 11,345.60 | 10,790.55 | 18,976.54 | 18,976.54 |
| End-to-end successes | 17 | 12,313.60 | 11,699.18 | 19,976.57 | 19,976.57 |
| End-to-end all attempts | 18 | 12,838.05 | 11,980.79 | 21,753.73 | 21,753.73 |

Engine initialization: 7,323.67 ms (separate from per-question timings).
P95 is nearest-rank, exploratory with only 18 planned questions. Not a load benchmark.

## Question categories
| Type | N | Valid | F1 all |
|---|---:|---:|---:|
| basic | 5 | 4 | 27.5% |
| completeness | 3 | 3 | 32.3% |
| constrained | 3 | 3 | 51.2% |
| miscellaneous | 1 | 1 | 71.4% |
| project_related | 1 | 1 | 3.1% |
| semantic | 5 | 5 | 41.7% |

## Provisional rubric-based answer review

Reviewed 30 December 2026 by a ChatGPT assistant using the supplied frozen
review packet. Each generated answer was compared with the question, reference
answer and fact list; each generated claim object was evaluated against its
actual cited passages taken together. This is a single-reviewer, assistant
judgement, not independent human adjudication, inter-rater agreement, or a
validated automatic judge. No evaluation settings were changed.

| Answer outcome | Count / 18 | Percentage |
|---|---:|---:|
| Fully correct | 5 | 27.8% |
| Partially correct | 7 | 38.9% |
| Incorrect | 2 | 11.1% |
| Effective abstention | 3 | 16.7% |
| Generation error | 1 | 5.6% |
| Uncertain | 0 | 0.0% |

Among the 17 structurally valid outputs, 5/17 (29.4%) were fully correct.
Partial credit is reported as its own category, not blended into an
accuracy score. Question echoes accompanied by an insufficiency flag were
classified as effective abstentions because they did not answer the question.
These still contained structured claim objects, which explains why the
mechanical no-claim count is zero. A narrow identity/count answer can be
complete without repeating background already provided in the question or
extra unrequested dates. Some valid outputs ended with unfinished text.

| Claim-level citation outcome | Count / 23 | Percentage |
|---|---:|---:|
| Fully supported | 12 | 52.2% |
| Partially supported | 3 | 13.0% |
| Unsupported | 8 | 34.8% |
| Explicitly contradicted by its own cited passages | 0 | 0.0% |
| Uncertain | 0 | 0.0% |

These are claim-level decisions across the cited passages jointly, not
per-link precision over 47 citation links. A statement may be true according
to the reference but not established by the cited evidence. Conversely,
an alternative policy may have textual support yet be wrong for the
question's scope. Where a claim asserts a stronger condition than its citation
establishes, it is marked partially supported rather than assuming contradiction.
A zero explicit-contradiction count does not mean there were no errors.

### Failure analysis

- Correct retrieval and answer generation are distinct: some cited passages
  contained the correct answer, yet the model repeated the question.
- Correct lexical facts can occur with inappropriate attribution: one answer
  supplied both required scopes but the cited passages did not establish them.
- A related policy was selected for a question that required a different
  schedule and stabilization interval.
- Multi-document and comprehensive checklist questions produced incomplete
  responses, including unfinished claim text.
- One generation failed with a structured generation error. It remains in the
  denominator; no retry was performed.
- The insufficiency flag is not a calibrated abstention score: it was set even
  on some fully correct answers.

## Scope and limitations

The 18 examples are a small held-out split of a realistic enterprise dataset,
not representative of every real deployment or question category. Corpus
coverage is complete for this split but retrieval, evidence packing and
answer completeness are different failure points. Literal fact recall and
token overlap have known wording sensitivity. Distinct-document depths are
computed from at most 20 returned reranked chunks, not a separate 20-document
retrieval; do not compare directly to development chunk-depth results.
Sequential warm-model latencies are descriptive; P95 is effectively the
maximum for this sample. No concurrent load, production availability or
security certification is implied. Review packet and per-question labels
remain deliberately local, outside the repository.

The baseline is now frozen as a historical result. Improvements should be
developed on development data and measured on a new untouched evaluation
set, not tuned on these 18 questions.

## Reproducibility and integrity

- Frozen source checkpoint: `30a1233`.
- The original run manifest was written before the held-out split was read.
- One attempt per question, no retry, no configuration search, no held-out tuning.
- Original run directory: `data/evaluation/final_heldout_runs/20261229T130447503898Z/`.
- Use `python evaluate_final_rag.py --self-test` to validate evaluation logic.
  Do not rerun the completed held-out assessment.
- The local `factuality_review.json` records question IDs, labels, reasons and
  claim references; raw questions, source passages, model weights and run
  artifacts are excluded from Git.

| Local artifact | SHA-256 |
|---|---|
| `freeze_manifest.json` | `6efcb295611bc936c2b1cfec28bf499fc2435da254339472c6e12a96f5448ff4` |
| `results.json` | `edcb6aec3f33ab6ea2bcf8daa6f005ebab7a2199cc1b9fbfd18784788c8cc933` |
| `summary.md` | `69be04439b3ca171e24f706280a53db0c53a6b637feadc8c19f2f08eaf954f75` |
| `review_packet.json` | `82339687eebdbf112a6f6ee3a3ee1046b7510b5313ad398b5894ca82e3d46813` |
| `factuality_review.json` | `2e1a09a7bbddde16854d0e5958a5a68a9e3be11fc78a2f515934a7061283a1ae` |

## Checkpoint validation

510 regression tests, 46 evaluator/audit self-tests (including nine for the
frozen evaluator), and nine Streamlit interaction tests passed: 565 distinct
automated tests. Dependency checks and pinned environment comparisons passed.
The previously verified local deployment remains unchanged. These tests
verify software contracts and evaluation logic, not factual answer accuracy.
