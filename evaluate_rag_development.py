#!/usr/bin/env python3
"""Development-only evaluation for enterprise-search. Standard library only.

Run from project root with the existing venv: python evaluate_rag_development.py
No model downloads, dependencies, Git writes, or held-out dataset access.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
import unittest

VERSION = "1.0"
DEV_PATH = Path("data/evaluation/development_questions.jsonl")
DEV_SHA256 = "ae3b9125f72d39c549c29e15a715b73ce568cc507a5ec1ea6ddb17345a64dd51"
CHUNK_PATH = Path("data/processed/chunks/fixed_v2_B.jsonl")
THRESHOLDS = (None, -4.0, -2.0, 0.0, 1.0, 2.0)
DEPTHS = (1, 2, 3, 4, 5, 9)
PROMPT_BUDGETS = (1536, 3072)
BASELINE = "t=none|d=5|p=1536"
NEGATIVE_PROBES = (
    "What is the approved rollback policy for fictional Project ZZXQ-98471?",
    "Which employee owns the fictional ZXQ-75319 lunar data centre?",
    "What is the approved compliance deadline for invented protocol ZZXQ-61924?",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                require(isinstance(row, dict), "Expected object")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            yield row


def nonempty_text(x):
    return isinstance(x, str) and bool(x.strip())


def validate_development(records):
    require(len(records) == 43, f"Expected 43 development questions, got {len(records)}")
    seen = set()
    for row in records:
        for key in ("question_id", "question", "question_type", "gold_answer"):
            require(nonempty_text(row.get(key)), f"Missing/invalid {key}")
        qid = row["question_id"]
        require(qid not in seen, f"Duplicate question ID: {qid}")
        seen.add(qid)
        for key in ("expected_doc_ids", "answer_facts", "source_types"):
            items = row.get(key)
            require(isinstance(items, list) and items and all(map(nonempty_text, items)),
                    f"{qid}: invalid {key}")
            if key == "expected_doc_ids":
                require(len(set(items)) == len(items), f"{qid}: duplicate expected doc ID")
    return records


def preflight():
    require(Path("rag_engine.py").is_file(),
            "Run from the enterprise-search project folder.")
    digest = sha256(DEV_PATH)
    require(digest == DEV_SHA256, f"Development checksum mismatch: {digest}")
    records = validate_development(list(read_jsonl(DEV_PATH)))
    doc_ids = set()
    count = 0
    for chunk in read_jsonl(CHUNK_PATH):
        require(nonempty_text(chunk.get("document_id")), "Invalid chunk document_id")
        count += 1
        doc_ids.add(chunk["document_id"])
    expected = {d for row in records for d in row["expected_doc_ids"]}
    missing = sorted(expected - doc_ids)
    profile = {
        "development_sha256": digest, "chunk_file_sha256": sha256(CHUNK_PATH),
        "development_questions": len(records), "chunk_records": count,
        "chunk_documents": len(doc_ids), "expected_unique_documents": len(expected),
        "document_references": sum(len(r["expected_doc_ids"]) for r in records),
        "answer_facts": sum(len(r["answer_facts"]) for r in records),
        "question_types": dict(Counter(r["question_type"] for r in records)),
        "missing_expected_document_ids": missing,
        "questions_with_all_expected_documents_in_chunk_file": sum(
            set(r["expected_doc_ids"]) <= doc_ids for r in records),
        "held_out_accessed": False,
    }
    return records, profile


def unique_docs(items):
    return list(dict.fromkeys(item["document_id"] for item in items))


def doc_metrics(items, expected, k=None):
    """Unique document order, optionally restricted by document rank (not chunk rank)."""
    docs = unique_docs(items)
    if k is not None:
        docs = docs[:k]
    relevant = set(expected)
    hits = len(relevant.intersection(docs))
    rank = next((i for i, d in enumerate(docs, 1) if d in relevant), None)
    return {
        "returned_documents": len(docs),
        "relevant_documents": hits,
        "hit": float(hits > 0),
        "recall": hits / len(relevant) if relevant else None,
        "precision_returned": hits / len(docs) if docs else 0.0,
        "precision_at_k": hits / k if k is not None else None,
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "all_expected": float(bool(relevant) and hits == len(relevant)),
    }


def tokens(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def lexical_metrics(answer, gold, facts):
    a, b = tokens(answer), tokens(gold)
    overlap = sum((Counter(a) & Counter(b)).values())
    # Full token-sequence inclusion is intentionally strict; paraphrases may score zero.
    normalized = " " + " ".join(a) + " "
    flags = [bool(tokens(f)) and (" " + " ".join(tokens(f)) + " ") in normalized
             for f in facts]
    return {
        "exact_match": float(a == b),
        "token_f1": 2 * overlap / (len(a) + len(b)) if a or b else 0.0,
        "fact_literal_recall": sum(flags) / len(flags) if flags else None,
        "matched_fact_indices": [i for i, hit in enumerate(flags, 1) if hit],
    }


def threshold_label(t):
    return "none" if t is None else f"{t:g}"


def config_key(t, d, p):
    return f"t={threshold_label(t)}|d={d}|p={p}"


def check_retrieval(result, depth):
    require(isinstance(result, dict), "Invalid retrieval result")
    items = result.get("results")
    require(isinstance(items, list) and type(result.get("result_count")) is int
            and result["result_count"] == len(items) <= depth, "Retrieval count mismatch")
    scores = []
    ids = set()
    for i, item in enumerate(items, 1):
        require(item["rank"] == i and nonempty_text(item["document_id"]),
                "Invalid rank/document ID")
        require(nonempty_text(item["chunk_id"]) and item["chunk_id"] not in ids,
                "Duplicate/invalid chunk ID")
        ids.add(item["chunk_id"])
        score = item["score"]
        require(type(score) in (int, float) and math.isfinite(score),
                "Nonfinite/invalid reranker score")
        require(not scores or score <= scores[-1], "Scores not sorted")
        scores.append(score)
    return items


def context_metrics(context, expected):
    items = context["selected_evidence"]
    budget = context["budget"]
    return {
        **doc_metrics(items, expected),
        "selected_chunks": len(items), "empty_context": float(not items),
        "prompt_tokens": budget["prompt_tokens"],
        "rejection_reasons": context["statistics"]["rejection_reasons"],
        "selected_chunk_ids": [item["chunk_id"] for item in items],
        "selected_document_ids": unique_docs(items),
    }


def generation_metrics(result, row):
    claims = result["structured_output"]["claims"]
    insufficient = result["structured_output"]["insufficient_evidence"]
    evidence = result["context"]["selected_evidence"]
    by_ref = {item["evidence_reference"]: item for item in evidence}
    references = [(claim, r) for claim in claims for r in claim["references"]]
    require(all(r in by_ref for _, r in references), "Invalid generated citation")
    cited = [by_ref[r] for _, r in references]
    # Evaluate plain claim text, without citation labels or refusal boilerplate.
    plain = " ".join(claim["text"] for claim in claims)
    lexical = lexical_metrics(plain, row["gold_answer"], row["answer_facts"])
    return {
        "status": "ok",
        "answer": result["answer"], "claims": claims,
        "insufficient_evidence": insufficient, "no_claims": not claims,
        "generation_skipped": result["generation_skipped"],
        "lexical": lexical,
        "cited_document_metrics": doc_metrics(cited, row["expected_doc_ids"]),
        "citation_links": len(references),
        "citation_links_to_expected_docs": sum(
            by_ref[r]["document_id"] in row["expected_doc_ids"] for _, r in references),
        "evidence_for_review": [
            {k: item[k] for k in ("evidence_reference", "document_id", "chunk_id",
                                  "title", "text") if k in item} for item in evidence
        ],
        "latency_ms": result["latency_ms"],
        "usage": (result["generation"] or {}).get("usage"),
    }


def mean(values):
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def percentile(values, p):
    vals = sorted(values)
    return vals[max(0, math.ceil(p * len(vals)) - 1)] if vals else None


def error_info(exc):
    return {"type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc()}


def metrics_average(rows, fields):
    return {f: mean([r.get(f) for r in rows]) for f in fields}


def aggregate(report):
    rows = report["questions"]
    retrieval = [q for q in rows if "retrieval" in q]
    out = {"processed": len(rows), "retrieval_successes": len(retrieval),
           "retrieval_errors": len(rows) - len(retrieval)}
    fields = ("hit", "recall", "precision_returned", "precision_at_k",
              "reciprocal_rank", "all_expected")
    out["retrieval"] = {
        k: metrics_average([q["retrieval"][k] for q in retrieval], fields)
        for k in ("1", "3", "5", "10", "20", "all")
    }
    out["retrieval_latency_ms"] = {
        "mean": mean([q["retrieval_ms"] for q in retrieval]),
        "p95": percentile([q["retrieval_ms"] for q in retrieval], .95)}
    grid = {}
    for key in report["configurations"]:
        vals = [q["contexts"][key] for q in rows if key in q.get("contexts", {})
                and "error" not in q["contexts"][key]]
        grid[key] = {
            "successes": len(vals), "missing_or_errors": len(rows) - len(vals),
            **metrics_average(vals, ("hit", "recall", "precision_returned",
                "all_expected", "empty_context", "selected_chunks", "prompt_tokens")),
            "negative_probe_empty": sum(
                p.get("contexts", {}).get(key, {}).get("empty_context", 0)
                for p in report["negative_probes"]),
            "negative_probe_successes": sum(
                "empty_context" in p.get("contexts", {}).get(key, {})
                for p in report["negative_probes"]),
        }
    out["context_grid"] = grid
    for key in report["generation_configurations"]:
        results = [q.get("generations", {}).get(key, {}) for q in rows]
        ok = [g for g in results if g.get("status") == "ok"]
        lexical = ("exact_match", "token_f1", "fact_literal_recall")
        # Failed and not-run rows are not silently considered valid abstentions.
        out.setdefault("generation", {})[key] = {
            "successes": len(ok),
            "errors": sum(g.get("status") == "error" for g in results),
            "not_run": sum(not g for g in results),
            "no_claims": sum(g["no_claims"] for g in ok),
            "insufficient_evidence": sum(g["insufficient_evidence"] for g in ok),
            "generation_skipped": sum(g["generation_skipped"] for g in ok),
            "lexical_success_only": metrics_average([g["lexical"] for g in ok], lexical),
            "lexical_all_processed_errors_as_zero": {
                f: sum(g["lexical"][f] or 0 for g in ok) / len(rows) if rows else None
                for f in lexical},
            "cited_doc_metrics_success_only": metrics_average(
                [g["cited_document_metrics"] for g in ok], fields),
            "citation_links": sum(g["citation_links"] for g in ok),
            "citation_links_to_expected_docs": sum(g["citation_links_to_expected_docs"] for g in ok),
            "context_plus_generation_ms_mean": mean([g["latency_ms"] for g in ok]),
            "context_plus_generation_ms_p95": percentile([g["latency_ms"] for g in ok], .95),
        }
    return out


def fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def summary_markdown(report):
    a = report["aggregate"]
    p = report["profile"]
    lines = [
        "# Development RAG evaluation report", "",
        f"Run: {report['run_id']} — **{report['status']}**",
        f"Processed: {a['processed']}/{report['planned_questions']} development questions.",
        f"Held-out questions accessed: **No**. Script v{VERSION}.",
        f"Retrieval successes: {a['retrieval_successes']}; errors: {a['retrieval_errors']}.",
        "", "## Dataset integrity",
        f"- Development SHA-256: `{p['development_sha256']}` (verified)",
        f"- Local chunks: {p['chunk_records']:,} across {p['chunk_documents']:,} documents.",
        f"- Expected documents: {p['expected_unique_documents']} unique; "
        f"{len(p['missing_expected_document_ids'])} missing from chunk file.",
        f"- Questions with all expected documents present: "
        f"{p['questions_with_all_expected_documents_in_chunk_file']}/{p['development_questions']}.",
        "- Chunk-file coverage is not proof of live index coverage.", "",
        "## Retrieval — distinct documents in ranked chunk order", "",
        "| Document depth | Hit | Recall | Precision@k | MRR | All expected |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in a["retrieval"].items():
        lines.append(f"| {k} | {fmt(r['hit'], True)} | {fmt(r['recall'], True)} | "
                     f"{fmt(r['precision_at_k'], True)} | {fmt(r['reciprocal_rank'])} | "
                     f"{fmt(r['all_expected'], True)} |")
    lines += ["", "Retrieval depth is measured in distinct documents among the top 20 chunks. "
              "Precision@k uses k as denominator even if fewer documents were returned. "
              "Results are macro-averages over successful retrievals.",
              f"Retrieval latency mean / p95: {fmt(a['retrieval_latency_ms']['mean'])} / "
              f"{fmt(a['retrieval_latency_ms']['p95'])} ms.", "",
              "## Evidence packing experiments", "",
              "Each configuration uses the same ranked candidates and the actual structured prompt tokenizer. "
              "Thresholds are raw cross-encoder logits, not probabilities. "
              "Negative probes are synthetic diagnostics, not validated unanswerable benchmark questions.",
              "", "| Configuration | OK | Recall | Precision | All expected | Empty | Mean tokens | Empty probes |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in a["context_grid"].items():
        # Render escape pipes, keep configurations readable.
        name = k.replace("|", ", ") + (" (baseline)" if k == BASELINE else "")
        lines.append(f"| {name} | {r['successes']} | {fmt(r['recall'], True)} | "
                     f"{fmt(r['precision_returned'], True)} | {fmt(r['all_expected'], True)} | "
                     f"{fmt(r['empty_context'], True)} | {fmt(r['prompt_tokens'])} | "
                     f"{int(r['negative_probe_empty'])}/{r['negative_probe_successes']} |")
    lines += ["", "## Generated answers (development only)", ""]
    if not a.get("generation"):
        lines.append("Generation was disabled for this run.")
    for k, g in a.get("generation", {}).items():
        lex = g["lexical_success_only"]
        lines += [
            f"### {k.replace('|', ', ')}",
            f"- Valid structured outputs: {g['successes']}; failures: {g['errors']}; not run: {g['not_run']}.",
            f"- No claims: {g['no_claims']}; insufficient-evidence flag: {g['insufficient_evidence']}; "
            f"generation skipped: {g['generation_skipped']}.",
            f"- Lexical token F1 (valid outputs only): {fmt(lex['token_f1'], True)}.",
            f"- Strict literal answer-fact recall (valid outputs only): {fmt(lex['fact_literal_recall'], True)}.",
            f"- Token F1 counting failed/not-run processed questions as zero: "
            f"{fmt(g['lexical_all_processed_errors_as_zero']['token_f1'], True)}.",
            f"- Expected-document citation links: {g['citation_links_to_expected_docs']}/{g['citation_links']}.",
            f"- Context + generation latency mean / p95: {fmt(g['context_plus_generation_ms_mean'])} / "
            f"{fmt(g['context_plus_generation_ms_p95'])} ms.", "",
        ]
    lines += ["## Interpretation and next decisions",
              "- Document recall and precision measure provenance overlap, not whether a passage answers the question.",
              "- Citation links to expected documents do not establish claim support. Review claims against "
              "the cited passage text in results.json.",
              "- Exact match, token F1 and literal fact recall are lexical diagnostics, not factuality judgments; "
              "valid paraphrases can score poorly and unsupported claims can score well.",
              "- No configuration is automatically promoted. Choose candidates on development data, "
              "then validate answer quality before a single final held-out evaluation.",
              "- Errors are recorded separately. A partial run is not a complete benchmark.",
              "- All summaries and full question-level records are local. No Git changes are made by this script.", ""]
    if report.get("fatal_error"):
        lines += ["## Fatal error", f"{report['fatal_error']['type']}: {report['fatal_error']['message']}"]
    return "\n".join(lines) + "\n"


def atomic_write(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def checkpoint(report, dest):
    report["aggregate"] = aggregate(report)
    atomic_write(dest / "results.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    atomic_write(dest / "summary.md", summary_markdown(report))


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args):
    records, profile = preflight()
    if profile["missing_expected_document_ids"]:
        print("WARNING: some expected documents are absent from the chunk file; see report.", flush=True)
    records = records[:args.limit] if args.limit else records
    # Imports are delayed so --self-test works without the Mac's model stack.
    from rag_engine import RAGConfig, build_context, generate_structured_answer, STRUCTURED_SYSTEM_PROMPT
    from reranker import RerankedSearchEngine
    from local_llm import LocalLLMEngine

    class StructuredBudgetAdapter:
        def __init__(self, llm):
            self.llm = llm

        def context_budget(self, prompt, system_prompt, config):
            return self.llm.context_budget(prompt, system_prompt=STRUCTURED_SYSTEM_PROMPT, config=config)

    base = RAGConfig()
    base = replace(base, generation=replace(base.generation, max_new_tokens=256))
    require((base.candidate_depth, base.semantic_depth, base.keyword_depth,
             base.score_threshold, base.max_evidence_chunks, base.max_prompt_tokens)
            == (20, 20, 20, None, 5, 1536),
            "RAG defaults changed; verify experiment parameters before running.")
    # One-factor sweeps + combined threshold/evidence depth at baseline budget;
    # wider prompt budget tests only baseline threshold at depths 5 and 9.
    configs = {config_key(t, d, 1536): replace(base, score_threshold=t, max_evidence_chunks=d)
               for t in THRESHOLDS for d in DEPTHS}
    for p in PROMPT_BUDGETS[1:]:
        for d in (5, 9):
            configs[config_key(None, d, p)] = replace(base, max_evidence_chunks=d, max_prompt_tokens=p)
    generation_configs = {} if args.no_generation else {BASELINE: base}
    if args.compare_threshold is not None and not args.no_generation:
        key = config_key(args.compare_threshold, args.compare_depth, 1536)
        generation_configs[key] = configs[key]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = Path("data/evaluation/development_rag_runs") / run_id
    dest.mkdir(parents=True, exist_ok=False)
    report = {
        "version": VERSION, "run_id": run_id, "status": "running",
        "git_revision": git_revision(), "python": sys.version, "platform": platform.platform(),
        "source_sha256": {f: sha256(Path(f)) for f in ("rag_engine.py", "local_llm.py", "reranker.py")},
        "profile": profile, "planned_questions": len(records),
        "configurations": {k: asdict(v) for k, v in configs.items()},
        "generation_configurations": list(generation_configs),
        "questions": [], "negative_probes": [],
    }
    checkpoint(report, dest)
    print(f"Dataset verified. {len(records)} questions; {len(configs)} context configurations.", flush=True)
    print(f"Reports: {dest}", flush=True)
    start = time.perf_counter()

    def evaluate_one(engine, adapter, llm, question, row=None):
        q = {"question": question, "contexts": {}, "generations": {}}
        expected = row["expected_doc_ids"] if row else []
        if row:
            q.update({k: row[k] for k in
                      ("question_id", "question_type", "expected_doc_ids", "gold_answer", "answer_facts")})
        try:
            t = time.perf_counter()
            items = check_retrieval(engine.search(question, top_k=base.candidate_depth,
                                                  score_threshold=None), base.candidate_depth)
            q["retrieval_ms"] = (time.perf_counter() - t) * 1000
            q["ranked_candidates"] = [{k: i[k] for k in ("rank", "score", "document_id", "chunk_id")}
                                      for i in items]
            q["retrieval"] = {str(k): doc_metrics(items, expected, k) for k in (1, 3, 5, 10, 20)}
            q["retrieval"]["all"] = doc_metrics(items, expected)
        except Exception as exc:
            q["retrieval_error"] = error_info(exc)
            return q
        for key, config in configs.items():
            try:
                context = build_context(question, items, adapter, config)
                q["contexts"][key] = context_metrics(context, expected)
            except Exception as exc:
                q["contexts"][key] = {"error": error_info(exc)}
        if row:
            for key, config in generation_configs.items():
                if "error" in q["contexts"][key]:
                    q["generations"][key] = {"status": "error", "error": q["contexts"][key]["error"]}
                    continue
                try:
                    result = generate_structured_answer(question, items, llm, config)
                    require([i["chunk_id"] for i in result["context"]["selected_evidence"]]
                            == q["contexts"][key]["selected_chunk_ids"],
                            "Generation context differs from evaluated context")
                    q["generations"][key] = generation_metrics(result, row)
                except Exception as exc:
                    q["generations"][key] = {"status": "error", "error": error_info(exc)}
        return q

    try:
        with ExitStack() as resources:
            engine = resources.enter_context(RerankedSearchEngine(
                candidate_depth=base.candidate_depth, batch_size=base.reranker_batch_size,
                semantic_depth=base.semantic_depth, keyword_depth=base.keyword_depth))
            llm = resources.enter_context(LocalLLMEngine(context_size=base.context_size,
                cpu_threads=base.cpu_threads, batch_size=base.llm_batch_size, gpu_layers=0))
            report["initialisation_ms"] = (time.perf_counter() - start) * 1000
            adapter = StructuredBudgetAdapter(llm)
            for question in NEGATIVE_PROBES:
                report["negative_probes"].append(evaluate_one(engine, adapter, llm, question))
                checkpoint(report, dest)
            for i, row in enumerate(records, 1):
                print(f"[{i}/{len(records)}] {row['question_id']} — {row['question_type']}", flush=True)
                q = evaluate_one(engine, adapter, llm, row["question"], row)
                report["questions"].append(q)
                checkpoint(report, dest)
        a = aggregate(report)
        errors = a["retrieval_errors"] or any(v["missing_or_errors"] for v in a["context_grid"].values())
        errors = errors or any(v["errors"] or v["not_run"] for v in a.get("generation", {}).values())
        errors = errors or any("retrieval_error" in p or any("error" in c for c in p["contexts"].values())
                               for p in report["negative_probes"])
        report["status"] = "completed_with_errors" if errors else "complete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report["status"] = "failed"
        report["fatal_error"] = error_info(exc)
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        checkpoint(report, dest)
    print(f"\nEvaluation {report['status']}.\nSummary: {dest / 'summary.md'}\n"
          f"Full results: {dest / 'results.json'}", flush=True)
    return 0 if report["status"] == "complete" else 1


class EvaluationTests(unittest.TestCase):
    def test_unique_document_rank(self):
        items = [{"document_id": d} for d in ("A", "A", "B", "C")]
        r = doc_metrics(items, ["B", "C"], 2)
        self.assertEqual(r["recall"], .5)
        self.assertEqual(r["precision_at_k"], .5)
        self.assertEqual(r["reciprocal_rank"], .5)

    def test_missing_and_empty(self):
        r = doc_metrics([], ["A"], 5)
        self.assertEqual(r["recall"], 0)
        self.assertEqual(r["precision_at_k"], 0)
        self.assertEqual(r["all_expected"], 0)
        self.assertIsNone(doc_metrics([], [])["recall"])

    def test_fixed_denominator(self):
        r = doc_metrics([{"document_id": "A"}], ["A"], 5)
        self.assertEqual(r["precision_at_k"], .2)
        self.assertEqual(r["precision_returned"], 1)

    def test_lexical(self):
        r = lexical_metrics("Valid for 18 months.", "Valid for 18 months.", ["18 months", "8 months"])
        self.assertEqual(r["token_f1"], 1)
        self.assertEqual(r["fact_literal_recall"], .5)
        self.assertEqual(lexical_metrics("", "answer", ["answer"])["token_f1"], 0)

    def test_retrieval_validation(self):
        result = {"result_count": 2, "results": [
            {"rank": 1, "chunk_id": "c1", "document_id": "A", "score": 2.0},
            {"rank": 2, "chunk_id": "c2", "document_id": "A", "score": -1.0}]}
        self.assertEqual(len(check_retrieval(result, 20)), 2)
        result["results"][1]["score"] = float("nan")
        with self.assertRaises(ValueError):
            check_retrieval(result, 20)

    def test_citation_mapping(self):
        row = {"gold_answer": "18 months", "answer_facts": ["18 months"], "expected_doc_ids": ["A"]}
        result = {"structured_output": {"claims": [{"text": "18 months", "references": ["E1"]}],
                     "insufficient_evidence": False}, "answer": "18 months [E1]",
                  "context": {"selected_evidence": [{"evidence_reference": "E1", "document_id": "A",
                      "chunk_id": "c1", "text": "18 months"}]}, "generation_skipped": False,
                  "generation": {"usage": {}}, "latency_ms": 1}
        r = generation_metrics(result, row)
        self.assertEqual(r["citation_links_to_expected_docs"], 1)
        self.assertEqual(r["lexical"]["exact_match"], 1)
        result["structured_output"]["claims"][0]["references"] = ["E9"]
        with self.assertRaises(ValueError):
            generation_metrics(result, row)

    def test_generation_error_denominator(self):
        report = {"questions": [{"generations": {BASELINE: {"status": "error"}}}],
                  "configurations": {}, "generation_configurations": [BASELINE], "negative_probes": []}
        g = aggregate(report)["generation"][BASELINE]
        self.assertEqual(g["errors"], 1)
        self.assertEqual(g["no_claims"], 0)
        self.assertIsNone(g["lexical_success_only"]["token_f1"])
        self.assertEqual(g["lexical_all_processed_errors_as_zero"]["token_f1"], 0)

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], .95), 4)
        self.assertIsNone(percentile([], .95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Only run evaluator unit tests.")
    parser.add_argument("--limit", type=int, choices=range(1, 44), metavar="1-43",
                        help="Optional smoke run on first N development questions.")
    parser.add_argument("--no-generation", action="store_true", help="Retrieval/context evaluation only.")
    parser.add_argument("--compare-threshold", type=float, choices=THRESHOLDS[1:],
                        help="Also generate answers for this raw score threshold.")
    parser.add_argument("--compare-depth", type=int, choices=DEPTHS, default=5,
                        help="Evidence depth for optional second generation configuration.")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationTests)
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        return 1
    if args.self_test:
        return 0
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"Preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
