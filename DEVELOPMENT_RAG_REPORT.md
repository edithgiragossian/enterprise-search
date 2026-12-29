# Enterprise RAG — Development Evaluation Report

Date: 29 December 2026
Checkpoint: 15 — reusable orchestration and development evaluation
Starting Git revision: `dc627675ef16544f74dbd91e75eaa19466d4dfb5`

## Executive summary

The reusable `RAGEngine` connects hybrid retrieval and cross-encoder reranking
to token-budgeted structured generation, reusing loaded local model resources.
The development evaluation now measures document retrieval, context selection,
structured answer reliability, lexical overlap, provenance overlap and latency.
All 43 development questions were evaluated, followed by a controlled
prompt-budget comparison. The 18 held-out questions were not accessed.

The original configuration remains unchanged. Wider prompts produced small
lexical improvements, but weaker expected-document citation overlap and more
insufficient-evidence notices. Neither configuration has established semantic
citation correctness or production-level factuality.

## Dataset and reproducibility

| Property | Measured value |
|---|---:|
| Development questions | 43 |
| Held-out questions (not evaluated) | 18 |
| Indexed development chunks | 11,999 |
| Documents represented in chunk file | 1,000 |
| Unique expected documents | 89 |
| Total expected document references | 90 |
| Expected answer facts | 349 |
| Expected documents missing from chunk file | 0 |

All development questions had their expected document IDs represented in the
chunk file; this is not proof of live index coverage. Retrieval succeeded for all
43 questions. The development dataset and source files were checked before the
controlled comparison. Gold answers, answer facts and expected IDs were used
only for evaluation, not retrieval queries or generation prompts.

- Development JSONL SHA-256: `ae3b9125f72d39c549c29e15a715b73ce568cc507a5ec1ea6ddb17345a64dd51`
- Chunk-file SHA-256: `e9aa55142199ddb539d6217a72612d6cc7d995efc4189d64ae675c4ad7a85493`
- Baseline results SHA-256: `3cf720a25188dd2c2aea61f5b0391652d9995ac2dd0c1eb24a2bb2dede0464d3`
- Comparison results SHA-256: `94c82f2ed1ac96aa808b1be0970d07ffa6779408f92a684e2abe54f6a551f061`

Run IDs: `20261229T102020906035Z` and `20261229T105001609303Z`.
Question-level results remain local under `data/evaluation/` and are not staged.

## Retrieval baseline

Document ranks are computed by deduplicating document IDs in the top 20
reranked chunks. Precision@k divides by k even if fewer documents were returned.
Metrics are macro-averaged across the 43 development questions.

| Document depth | Hit rate | Recall | Precision@k | MRR | All expected |
|---|---:|---:|---:|---:|---:|
| 1 | 69.8% | 52.8% | 69.8% | 0.70 | 41.9% |
| 3 | 79.1% | 67.0% | 32.6% | 0.74 | 60.5% |
| 5 | 83.7% | 74.4% | 22.8% | 0.75 | 67.4% |
| 10 | 86.0% | 80.1% | 14.0% | 0.75 | 72.1% |
| 20 | 93.0% | 86.9% | 7.9% | 0.76 | 76.7% |

Mean retrieval latency was 800.90 ms; nearest-rank p95 was 1,034.33 ms.
Three questions had no expected document in the candidate set.

## Context-budget and threshold experiments

38 configurations were evaluated on all 43 questions (1,634 successful context
constructions), reusing each question's ranked candidates and actual model
tokenization. Generation was evaluated only on the baseline and one selected
candidate, not all 38 configurations.

| Raw score threshold | Evidence limit | Prompt budget | Document recall | Precision (returned docs) | Mean prompt tokens |
|---|---:|---:|---:|---:|---:|
| None | 5 | 1,536 | 68.5% | 34.3% | 1,427.21 |
| None | 9 | 1,536 | 68.5% | 34.3% | 1,433.77 |
| None | 5 | 3,072 | 74.4% | 33.3% | 1,595.84 |
| None | 9 | 3,072 | 77.9% | 24.9% | 2,733.33 |
| -4 | 5 | 1,536 | 65.8% | 34.8% | 1,265.56 |
| 0 | 5 | 1,536 | 58.5% | 50.2% | 877.81 |

Increasing the chunk limit alone at the baseline token budget did not increase
document recall. A wider prompt with five passages improved evidence recall
by 5.9 percentage points and was selected for one controlled generation run.

A threshold of zero rejected all three synthetic negative probes, but also
emptied seven development contexts, six of which had an expected document
somewhere in the candidate set. A raw cross-encoder score is not a calibrated
answerability probability.

## Controlled generation comparison

Both configurations used the same 20 candidate chunks, five evidence chunks at
most, a 4,096-token model context and a 256-token completion limit, temperature
0 and seed 42. Only the prompt budget changed (1,536 to 3,072). All 43 candidate
rankings and scores matched the baseline within the evaluator's tolerance.
Selected context IDs matched the original wider-budget experiment for all 42
successful candidate generations; the failed output has no returned context
for this check.

| Metric | Baseline | Wider prompt |
|---|---:|---:|
| Valid structured responses | 41/43 | 42/43 |
| Generation errors | 2 | 1 |
| Successful outputs reporting insufficient evidence | 25/41 | 31/42 |
| Token F1 (errors counted as zero) | 32.2% | 34.3% |
| Token F1 (valid outputs only) | 33.8% | 35.1% |
| Strict literal fact recall (valid outputs only) | 2.4% | 2.4% |
| Citation links to expected documents | 63/111 | 58/112 |
| Mean context + generation latency | 10.24 s | 11.42 s |
| Nearest-rank p95 context + generation latency | 14.90 s | 15.67 s |
| Total run duration | 527.85 s | 574.23 s |

Among 41 valid paired answers with matching retrieval and context, token F1
improved on 17, remained unchanged on 15 and worsened on nine; the mean paired
change was +1.2 percentage points. The constrained category improved from
22.0% to 38.8% (errors counted as zero), but basic questions declined from
44.4% to 42.7%. These small development samples are descriptive, not a
statistical demonstration of superiority.

All three invented negative probes produced a claim with no score threshold;
with threshold zero they returned no claims and skipped generation. This
demonstrates behavior on these probes only, not general answerability accuracy.

## Generation failures and factuality limitations

- `qst_0294`: duplicate claim text on both configurations. Strict validation
  correctly rejected the output. Do not silently weaken the validator.
- `qst_0394`: baseline exceeded its completion limit; the wider configuration
  produced a structurally valid answer within 256 tokens, but validity does
  not establish answer completeness.
- `qst_0016`: both configurations gave a 90-day figure while the gold answer
  specifies a 30-day default contractor access period. Signals a retrieval and
  grounding failure, not merely a formatting error.
- `qst_0437`: candidate named a different team from the gold answer and omitted
  the required count; corpus-wide aggregation remains unreliable.
- A correct core fact can still receive a low literal-fact score when the model
  paraphrases the gold fact. Lexical scores do not measure entailment.
- Expected-document citation overlap identifies candidate provenance, not
  whether the individual cited passage supports a claim.
- Insufficient-evidence flags are not automatically correct refusals.
- Separate-run timing, small sample sizes, synthetic probes, corpus sampling and
  the small local model limit generalization. No held-out evaluation was run.

## Decision and next milestones

Retain the original 1,536-token, maximum-five-evidence, no-threshold default.
Increasing the prompt budget modestly improved lexical F1, but the citation
overlap decreased from 56.8% to 51.8% and mean generation-stage latency increased
by approximately 11.6%. The evidence does not justify changing production
defaults yet.

Prioritize claim-level evidence verification, evidence attribution and calibrated
abstention on development data. Retain strict schema and citation-membership
validation. Evaluate duplicate-claim recovery and explicit generation-limit
handling without treating failed outputs as correct refusals. A final held-out
evaluation must occur only after the configuration and decision rules are frozen.

## Reproduction

From the project root with the existing virtual environment active:

```bash
python -m unittest discover -s . -p 'test_*.py' -q
python -m pip check
python evaluate_rag_development.py
python compare_rag_development.py --baseline data/evaluation/development_rag_runs/<RUN_ID>/results.json
```

The first evaluator includes eight unit tests; the comparison includes four.
The existing project regression suite previously passed 445/445, including
32 reusable orchestration tests. Checkpoint preparation reruns these suites
and validates the dependency environment before staging the documented changes.
No new dependency or paid API was introduced.
