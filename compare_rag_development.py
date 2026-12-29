#!/usr/bin/env python3
"""Compare the existing development baseline against a wider evidence budget.

Run from enterprise-search with its active venv and evaluate_rag_development.py.
No held-out records, downloads, dependency changes or Git modifications.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time
import unittest

import evaluate_rag_development as ev

BASELINE_FILE = Path("data/evaluation/development_rag_runs/20261229T102020906035Z/results.json")
BASELINE = ev.BASELINE
CANDIDATE = "t=none|d=5|p=3072"
FIELDS = ("rag_engine.py", "local_llm.py", "reranker.py")


def validate_baseline(baseline, records, profile, verify_files=True):
    ev.require(baseline["version"] == "1.0", "Unexpected baseline evaluator version.")
    ev.require(baseline["status"] in ("complete", "completed_with_errors"), "Incomplete baseline.")
    ev.require(baseline["planned_questions"] == len(records) == len(baseline["questions"]) == 43,
               "Baseline must contain all 43 development records.")
    ev.require(baseline["profile"]["held_out_accessed"] is False, "Held-out flag was not false.")
    for key in ("development_sha256", "chunk_file_sha256"):
        ev.require(baseline["profile"][key] == profile[key], f"Changed dataset: {key}")
    for row, previous in zip(records, baseline["questions"]):
        for field in ("question_id", "question", "expected_doc_ids", "gold_answer", "answer_facts"):
            ev.require(row[field] == previous[field], f"Baseline mismatch: {row['question_id']} {field}")
        ev.require(BASELINE in previous["generations"] and CANDIDATE in previous["contexts"],
                   f"Missing baseline or candidate context for {row['question_id']}")
    if verify_files:
        for fname in FIELDS:
            ev.require(ev.sha256(Path(fname)) == baseline["source_sha256"][fname],
                       f"{fname} changed since baseline; comparison would be confounded.")


def ranked_match(items, previous):
    if len(items) != len(previous):
        return False
    return all(i["rank"] == p["rank"] and i["chunk_id"] == p["chunk_id"]
               and i["document_id"] == p["document_id"]
               and math.isclose(i["score"], p["score"], rel_tol=1e-5, abs_tol=1e-5)
               for i, p in zip(items, previous))


def ok(g):
    return g.get("status") == "ok"


def metrics(rows, config):
    g = [row[config] for row in rows if config in row]
    valid = [x for x in g if ok(x)]
    return {
        "processed": len(g),
        "valid": len(valid),
        "errors": sum(x.get("status") == "error" for x in g),
        "no_claims": sum(x["no_claims"] for x in valid),
        "insufficient": sum(x["insufficient_evidence"] for x in valid),
        "f1_all": sum(x["lexical"]["token_f1"] for x in valid) / len(g) if g else None,
        "f1_valid": ev.mean([x["lexical"]["token_f1"] for x in valid]),
        "fact_literal_valid": ev.mean([x["lexical"]["fact_literal_recall"] for x in valid]),
        "citation_links": sum(x["citation_links"] for x in valid),
        "citation_links_expected": sum(x["citation_links_to_expected_docs"] for x in valid),
        "mean_ms": ev.mean([x["latency_ms"] for x in valid]),
        "p95_ms": ev.percentile([x["latency_ms"] for x in valid], .95),
    }


def paired_statistics(rows):
    pairs = [q for q in rows if "candidate" in q]
    clean = [q for q in pairs if q.get("ranked_match") is True and q.get("context_match") is True]
    both = [q for q in clean if ok(q["baseline"]) and ok(q["candidate"])]
    deltas = [q["candidate"]["lexical"]["token_f1"] - q["baseline"]["lexical"]["token_f1"] for q in both]
    return {
        "compared": len(pairs), "retrieval_and_context_matched": len(clean), "valid_on_both": len(both),
        "candidate_f1_higher": sum(d > 1e-10 for d in deltas),
        "candidate_f1_lower": sum(d < -1e-10 for d in deltas),
        "candidate_f1_equal": sum(abs(d) <= 1e-10 for d in deltas),
        "mean_paired_f1_delta": ev.mean(deltas),
        "baseline": metrics(pairs, "baseline"), "candidate": metrics(pairs, "candidate"),
        "matched_baseline": metrics(clean, "baseline"), "matched_candidate": metrics(clean, "candidate"),
        "categories": {typ: {k: metrics([q for q in pairs if q["question_type"] == typ], k)
                            for k in ("baseline", "candidate")}
                       for typ in sorted({q["question_type"] for q in pairs})},
    }


def report_text(report):
    a = report["aggregate"]
    b, c = a["baseline"], a["candidate"]
    def pc(x):
        return "—" if x is None else f"{x:.1%}"
    def ms(x):
        return "—" if x is None else f"{x/1000:.2f} s"
    lines = ["# Controlled RAG evidence-budget comparison", "",
             f"Run: {report['run_id']} — **{report['status']}**",
             f"Baseline: {report['baseline_run']}. Processed: {a['compared']}/43.",
             "Held-out questions accessed: **No**.",
             "", "## Experimental change",
             "- Baseline: 5 evidence chunks, 1,536 prompt tokens, 256 completion tokens.",
             "- Candidate: 5 evidence chunks, 3,072 prompt tokens, 256 completion tokens.",
             "- Same 20 ranked chunk candidates, no threshold, same model settings and seeds.",
             "- Any 512-token retry is a separate diagnostic, excluded from primary comparison.",
             f"- Matching retrieval ranks/scores and candidate context IDs: {a['retrieval_and_context_matched']}/{a['compared']}.",
             "", "| Metric | Baseline | Wider prompt |", "|---|---:|---:|",
             f"| Valid structured responses | {b['valid']}/{b['processed']} | {c['valid']}/{c['processed']} |",
             f"| Generation errors | {b['errors']} | {c['errors']} |",
             f"| No claims | {b['no_claims']} | {c['no_claims']} |",
             f"| Insufficient evidence flags (valid responses) | {b['insufficient']} | {c['insufficient']} |",
             f"| Token F1, errors scored zero | {pc(b['f1_all'])} | {pc(c['f1_all'])} |",
             f"| Token F1, successful outputs only | {pc(b['f1_valid'])} | {pc(c['f1_valid'])} |",
             f"| Literal fact recall, successful outputs only | {pc(b['fact_literal_valid'])} | {pc(c['fact_literal_valid'])} |",
             f"| Expected-document citation links | {b['citation_links_expected']}/{b['citation_links']} | {c['citation_links_expected']}/{c['citation_links']} |",
             f"| Mean context + generation latency | {ms(b['mean_ms'])} | {ms(c['mean_ms'])} |",
             f"| p95 context + generation latency | {ms(b['p95_ms'])} | {ms(c['p95_ms'])} |",
             "", "## Paired successful responses",
             f"- Both valid with matching retrieval/context: {a['valid_on_both']}.",
             f"- Token F1 improved / unchanged / worsened: {a['candidate_f1_higher']} / {a['candidate_f1_equal']} / {a['candidate_f1_lower']}.",
             f"- Mean paired token F1 change: {pc(a['mean_paired_f1_delta'])} (percentage-point change).",
             "", "## Question categories (all processed, errors score zero)", "",
             "| Category | Questions | Baseline F1 | Wider prompt F1 |", "|---|---:|---:|---:|"]
    for typ, d in a["categories"].items():
        lines.append(f"| {typ} | {d['candidate']['processed']} | {pc(d['baseline']['f1_all'])} | {pc(d['candidate']['f1_all'])} |")
    lines += ["", "## Errors and token-limit retry diagnostics"]
    for q in report["questions"]:
        if not ok(q.get("candidate", {})):
            err = q.get("candidate", {}).get("error", {})
            lines.append(f"- {q['question_id']}: {err.get('message', 'not generated')}")
        if "retry_512" in q:
            g = q["retry_512"]
            lines.append(f"- {q['question_id']}: separate retry at 512 completion tokens — {g['status']}.")
        if q.get("ranked_match") is False or q.get("context_match") is False:
            lines.append(f"- {q['question_id']}: ranking/context drift, excluded from clean paired statistics.")
    lines += ["", "## Synthetic negative diagnostics",
              "These probes are invented examples, not validated unanswerable benchmark data.",
              "| Probe | No-threshold claims | Threshold 0 claims | Threshold 0 skipped |",
              "|---|---:|---:|---:|"]
    for i, p in enumerate(report["probes"], 1):
        def cell(k, f):
            x = p.get(k, {})
            if x.get("status") != "ok": return "error"
            return str(len(x["claims"])) if f == "claims" else str(x["generation_skipped"])
        lines.append(f"| {i} | {cell('none','claims')} | {cell('zero','claims')} | {cell('zero','skip')} |")
    lines += ["", "## Limitations",
              "- Lexical metrics are not factuality or entailment scores. Citation links to expected documents do not establish support.",
              "- More retrieved evidence can expose the model to irrelevant or contradictory text; wider prompts are not automatically better.",
              "- Baseline timing was collected in a separate run. Timing comparisons are descriptive.",
              "- Successful diagnostic retries do not replace primary experimental outcomes.",
              "- Synthetic probes are too few to calibrate an abstention threshold.",
              "- No production configuration is changed and held-out evaluation remains untouched."]
    if report.get("fatal_error"):
        lines += ["", "## Fatal error", report["fatal_error"]["message"]]
    return "\n".join(lines) + "\n"


def checkpoint(report, dest):
    report["aggregate"] = paired_statistics(report["questions"])
    ev.atomic_write(dest / "results.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    ev.atomic_write(dest / "summary.md", report_text(report))


def run(baseline_path):
    records, profile = ev.preflight()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    validate_baseline(baseline, records, profile)
    from rag_engine import RAGConfig, generate_structured_answer
    from reranker import RerankedSearchEngine
    from local_llm import LocalLLMEngine
    base = RAGConfig()
    base = replace(base, generation=replace(base.generation, max_new_tokens=256))
    ev.require(asdict(base) == baseline["configurations"][BASELINE], "Baseline configuration changed.")
    wider = replace(base, max_prompt_tokens=3072)
    ev.require(asdict(wider) == baseline["configurations"][CANDIDATE], "Candidate config mismatch.")
    longer = replace(wider, generation=replace(wider.generation, max_new_tokens=512))
    zero = replace(wider, score_threshold=0.0)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = Path("data/evaluation/development_rag_comparisons") / run_id
    dest.mkdir(parents=True, exist_ok=False)
    report = {"run_id": run_id, "status": "running", "baseline_run": baseline["run_id"],
              "baseline_results_sha256": ev.sha256(baseline_path), "profile": profile,
              "source_sha256": baseline["source_sha256"], "configurations": {
                  "baseline": asdict(base), "candidate": asdict(wider), "retry_512": asdict(longer),
                  "negative_probe_zero": asdict(zero)}, "questions": [], "probes": []}
    print(f"Baseline and source files verified. Reports: {dest}", flush=True)
    checkpoint(report, dest)
    t = time.perf_counter()

    def generate(question, items, cfg, row=None):
        try:
            result = generate_structured_answer(question, items, llm, cfg)
            if row is None:
                return {"status": "ok", "claims": result["structured_output"]["claims"],
                        "insufficient_evidence": result["structured_output"]["insufficient_evidence"],
                        "generation_skipped": result["generation_skipped"], "answer": result["answer"]}
            g = ev.generation_metrics(result, row)
            g["selected_chunk_ids"] = [e["chunk_id"] for e in result["context"]["selected_evidence"]]
            g["context"] = ev.context_metrics(result["context"], row["expected_doc_ids"])
            return g
        except Exception as exc:
            return {"status": "error", "error": ev.error_info(exc)}

    try:
        with ExitStack() as stack:
            engine = stack.enter_context(RerankedSearchEngine(candidate_depth=base.candidate_depth,
                batch_size=base.reranker_batch_size, semantic_depth=base.semantic_depth,
                keyword_depth=base.keyword_depth))
            llm = stack.enter_context(LocalLLMEngine(context_size=base.context_size, cpu_threads=base.cpu_threads,
                batch_size=base.llm_batch_size, gpu_layers=0))
            for i, (row, previous) in enumerate(zip(records, baseline["questions"]), 1):
                print(f"[{i}/43] {row['question_id']} — {row['question_type']}", flush=True)
                q = {"question_id": row["question_id"], "question_type": row["question_type"],
                     "question": row["question"], "gold_answer": row["gold_answer"],
                     "answer_facts": row["answer_facts"], "expected_doc_ids": row["expected_doc_ids"],
                     "baseline": previous["generations"][BASELINE]}
                try:
                    items = ev.check_retrieval(engine.search(row["question"], top_k=base.candidate_depth,
                                                score_threshold=None), base.candidate_depth)
                    q["ranked_match"] = ranked_match(items, previous["ranked_candidates"])
                    g = generate(row["question"], items, wider, row)
                    q["candidate"] = g
                    q["context_match"] = (g.get("selected_chunk_ids") ==
                                         previous["contexts"][CANDIDATE]["selected_chunk_ids"]) if ok(g) else None
                    if not ok(g) and "token limit" in g.get("error", {}).get("traceback", "").lower():
                        q["retry_512"] = generate(row["question"], items, longer, row)
                except Exception as exc:
                    q["candidate"] = {"status": "error", "error": ev.error_info(exc)}
                report["questions"].append(q)
                checkpoint(report, dest)
            for question in ev.NEGATIVE_PROBES:
                print("Running synthetic negative probe", flush=True)
                p = {"question": question}
                try:
                    items = ev.check_retrieval(engine.search(question, top_k=base.candidate_depth,
                                                    score_threshold=None), base.candidate_depth)
                    p["none"] = generate(question, items, wider)
                    p["zero"] = generate(question, items, zero)
                except Exception as exc:
                    p["error"] = ev.error_info(exc)
                report["probes"].append(p)
                checkpoint(report, dest)
        report["status"] = "completed_with_errors" if any(
            not ok(q["candidate"]) or q.get("ranked_match") is False or q.get("context_match") is False
            for q in report["questions"]) or any(not ok(p.get(k, {})) for p in report["probes"] for k in ("none","zero")) else "complete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report["status"] = "failed"
        report["fatal_error"] = ev.error_info(exc)
    finally:
        report["elapsed_seconds"] = time.perf_counter() - t
        checkpoint(report, dest)
    print(f"\nComparison {report['status']}.\nSummary: {dest / 'summary.md'}\nFull results: {dest / 'results.json'}", flush=True)
    # Opening the specific results folder avoids asking the user to paste paths.
    if sys.platform == "darwin":
        import subprocess
        subprocess.run(["open", str(dest)], check=False)
    return 0 if report["status"] == "complete" else 1


class Tests(unittest.TestCase):
    def test_ranked_match(self):
        x = [{"rank": 1, "chunk_id": "a", "document_id": "d", "score": 1.0}]
        self.assertTrue(ranked_match(x, x))
        self.assertFalse(ranked_match(x, []))
        self.assertFalse(ranked_match(x, [{**x[0], "score": 2.0}]))
    def test_metrics_error(self):
        m = metrics([{"candidate": {"status": "error"}}], "candidate")
        self.assertEqual(m["f1_all"], 0)
        self.assertEqual(m["errors"], 1)
        self.assertIsNone(m["f1_valid"])
    def test_empty_report(self):
        x = paired_statistics([])
        self.assertEqual(x["compared"], 0)
        self.assertIsNone(x["mean_paired_f1_delta"])
    def test_paired_delta(self):
        def g(f1):
            return {"status": "ok", "lexical": {"token_f1": f1, "fact_literal_recall": .1},
                    "no_claims": False, "insufficient_evidence": False, "citation_links": 1,
                    "citation_links_to_expected_docs": 1, "latency_ms": 10}
        p = {"question_type": "basic", "baseline": g(.3), "candidate": g(.4),
             "ranked_match": True, "context_match": True}
        result = paired_statistics([p])
        self.assertEqual(result["candidate_f1_higher"], 1)
        self.assertAlmostEqual(result["mean_paired_f1_delta"], .1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_FILE)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        sys.exit(1)
    if not args.self_test:
        try:
            sys.exit(run(args.baseline))
        except (ValueError, OSError, ImportError, KeyError) as exc:
            print(f"Preflight failed: {exc}", file=sys.stderr)
            sys.exit(1)
