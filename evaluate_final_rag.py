#!/usr/bin/env python3
"""One frozen held-out assessment of the deployed RAG configuration.

No parameter sweep, retries, held-out tuning or paid evaluator calls.
Artifacts remain local; the review packet is for subsequent rubric-based factuality review, not an automatic semantic accuracy score.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import math
import statistics
import subprocess
import sys
from time import perf_counter
import unittest

import evaluate_rag_development as ev

HEAD = "30a1233"
TEST = Path("data/evaluation/test_questions.jsonl")
EXPECTED_TEST_SHA = "72832b7683886d277bca857e9f1cb3c7fb8c23b04cc3ee1cf6209102a80fd9b1"
CHUNK_SHA = "e9aa55142199ddb539d6217a72612d6cc7d995efc4189d64ae675c4ad7a85493"
MODEL = Path("models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf")
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
BASE_SOURCE = {"rag_engine.py":"93bc69f90196e0775048b736ddc02dfc0beeb364550abe6450fc17cf614e64b2",
               "local_llm.py":"b871937e39829f28b7494f24c623e007a511606096691d174b313f18e2cc89ac",
               "reranker.py":"e7530dcc4394f89a8a5c19047d9d80cc3a577a96aa6154a23c1e0a4032419384"}
ROOT = Path("data/evaluation/final_heldout_runs")
DEPTHS = (1,3,5,10,20)
N = 18
CONFIG = {"semantic_depth":20,"keyword_depth":20,"candidate_depth":20,"reranker_batch_size":1,
          "max_evidence_chunks":5,"max_prompt_tokens":1536,"context_size":4096,"cpu_threads":8,
          "llm_batch_size":256,"score_threshold":None,
          "generation":{"max_new_tokens":256,"temperature":0.0,"top_p":0.9,"top_k":40,"repeat_penalty":1.1,"seed":42}}
RUBRIC = {
    "answer": {
        "fully_correct":"Correctly answers all material requested facts/qualifications, without material factual errors.",
        "partially_correct":"At least one material requested fact is correct, but material facts/qualifications are missing or wrong.",
        "incorrect":"Materially incorrect, irrelevant, or no material requested fact correctly answered.",
        "abstained":"No substantive answer or claims; insufficient evidence explicitly acknowledged.",
        "generation_error":"Retrieval/generation failed or was interrupted; no evaluable output.",
        "uncertain":"The available grading evidence does not support a defensible judgement."
    },
    "claim_citation": {
        "supported":"All material content of the claim is supported by its cited passage(s) taken together.",
        "partially_supported":"Some material content is supported, but other material content is absent or not entailed.",
        "contradicted":"A material part conflicts with the cited evidence.",
        "unsupported":"Cited passages do not support the material claim.",
        "uncertain":"Evidence is ambiguous or insufficient for defensible judgement."
    },
    "rules":"Review generated claims and their actual cited passages, and compare answer completeness with question, gold answer and fact list. Do not infer support from lexical overlap or expected-document identity alone. Preserve conflicting conditions, units, time and scope. Treat explicit insufficiency flags separately from claim correctness. Do not change model or retrieval settings after inspecting held-out outcomes."
}


def require(ok,message):
    if not ok: raise RuntimeError(message)


def line_set(value):
    return {line.strip() for line in value.splitlines() if line.strip() and not line.startswith("#")}


def git(*args):
    return subprocess.check_output(["git",*args],text=True).rstrip("\n")


def frozen_inputs():
    require(sys.prefix != sys.base_prefix and Path(sys.prefix).resolve()==Path(".venv").resolve(),
            "Activate the original project .venv.")
    head=git("rev-parse","HEAD")
    require(head.startswith(HEAD),"Unexpected source checkpoint. Do not use held-out questions for tuning.")
    status=git("status","--porcelain","--untracked-files=all").splitlines()
    require(all(s=="?? evaluate_final_rag.py" for s in status),"Unexpected uncommitted changes.")
    for name,digest in BASE_SOURCE.items():
        require(ev.sha256(Path(name))==digest,f"Frozen development source differs: {name}")
    require(ev.sha256(ev.DEV_PATH)==ev.DEV_SHA256,"Development split checksum differs.")
    require(ev.sha256(ev.CHUNK_PATH)==CHUNK_SHA,"Frozen chunk corpus differs.")
    require(ev.sha256(MODEL)==MODEL_SHA,"Pinned generator weight checksum differs.")
    require(line_set(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))==
            line_set(Path("requirements.txt").read_text())==line_set(git("show","HEAD:requirements.txt")),
            "Core runtime dependencies changed.")
    from rag_engine import RAGConfig
    config=RAGConfig()
    config=replace(config,generation=replace(config.generation,max_new_tokens=256))
    require(asdict(config)==CONFIG,"Configuration does not match frozen development baseline.")
    files=(*BASE_SOURCE,"evaluate_rag_development.py","evaluate_final_rag.py","requirements.txt",
           "hybrid_search.py", "keyword_search.py", "semantic_search.py")
    # The retrieval engine itself checks its artifact/index contracts at load.
    sources={n:ev.sha256(Path(n)) for n in files if Path(n).is_file()}
    return config, {"version":"1.0","git_revision":head,"configuration":CONFIG,
                    "source_sha256":sources,"development_sha256":ev.DEV_SHA256,
                    "chunk_sha256":CHUNK_SHA,"generator_sha256":MODEL_SHA,
                    "expected_heldout_sha256":EXPECTED_TEST_SHA,"planned_questions":N,
                    "factuality_rubric":RUBRIC,
                    "protocol":"One attempt per question, frozen configuration, no threshold, no retries or tuning. Gold/facts/document labels are never passed into retrieval or generation. Retrieval errors and generation errors remain in denominators. No semantic automatic judge."}


def load_heldout():
    require(ev.sha256(TEST)==EXPECTED_TEST_SHA,"Held-out checksum differs from the previously recorded fingerprint.")
    records=list(ev.read_jsonl(TEST))
    require(len(records)==N,f"Expected {N} held-out questions, got {len(records)}.")
    seen=set()
    dev_ids={row["question_id"] for row in ev.validate_development(list(ev.read_jsonl(ev.DEV_PATH)))}
    for row in records:
        for k in ("question_id","question","question_type","gold_answer"):
            require(ev.nonempty_text(row.get(k)),f"Invalid held-out field: {k}")
        qid=row["question_id"]
        require(qid not in seen and qid not in dev_ids,"Duplicate or overlapping held-out question ID.")
        seen.add(qid)
        for k in ("expected_doc_ids","answer_facts","source_types"):
            values=row.get(k)
            require(isinstance(values,list) and values and all(ev.nonempty_text(x) for x in values),
                    f"Invalid held-out list: {k}")
            if k=="expected_doc_ids": require(len(values)==len(set(values)),"Duplicate expected document.")
    return records


def profile(records):
    docs=set()
    count=0
    for chunk in ev.read_jsonl(ev.CHUNK_PATH):
        docs.add(chunk["document_id"]);count+=1
    expected={d for q in records for d in q["expected_doc_ids"]}
    return {"questions":len(records),"chunk_count":count,"chunk_documents":len(docs),
            "expected_documents":len(expected),"missing_expected_documents":len(expected-docs),
            "all_expected_in_corpus":sum(set(q["expected_doc_ids"])<=docs for q in records),
            "expected_facts":sum(len(q["answer_facts"]) for q in records),
            "question_types":dict(Counter(q["question_type"] for q in records))}


def timing(values):
    v=[x for x in values if type(x) in (int,float) and math.isfinite(x) and x>=0]
    return {"n":len(v),"mean":statistics.fmean(v) if v else None,"median":statistics.median(v) if v else None,
            "p95":ev.percentile(v,.95),"max":max(v) if v else None}


def aggregate(rows):
    n=len(rows)
    retrieval=[r for r in rows if r.get("retrieval_status")=="ok"]
    valid=[r for r in rows if r.get("generation_status")=="ok"]
    contexts=[r for r in valid if "context" in r]
    def total_metric(key,k):
        return sum(r["retrieval"][str(k)][key] or 0 for r in retrieval)/n if n else None
    def sum_valid(key):
        return sum(r["generation"][key] for r in valid)
    def valid_lex(key):
        return ev.mean([r["generation"]["lexical"][key] for r in valid])
    def summarize_group(rows):
        valid=[r for r in rows if r.get("generation_status")=="ok"]
        return {"questions":len(rows),"valid_outputs":len(valid),
                "token_f1_all":sum(r["generation"]["lexical"]["token_f1"] for r in valid)/len(rows) if rows else None}
    return {
        "attempted":n,"retrieval_ok":len(retrieval),"valid_outputs":len(valid),
        "output_errors":n-len(valid),
        "retrieval_macro_all_attempts":{str(k):{key:total_metric(key,k) for key in ("hit","recall","precision_at_k","reciprocal_rank","all_expected")} for k in DEPTHS},
        "context_expected_document_recall_valid":ev.mean([r["context"]["recall"] for r in contexts]),
        "context_all_expected_valid":ev.mean([r["context"]["all_expected"] for r in contexts]),
        "token_f1_valid":valid_lex("token_f1"),
        "token_f1_all":sum(r["generation"]["lexical"]["token_f1"] for r in valid)/n if n else None,
        "exact_match_all":sum(r["generation"]["lexical"]["exact_match"] for r in valid)/n if n else None,
        "literal_fact_recall_all":sum(r["generation"]["lexical"]["fact_literal_recall"] or 0 for r in valid)/n if n else None,
        "literal_fact_recall_valid":valid_lex("fact_literal_recall"),
        "insufficient_evidence_flags":sum_valid("insufficient_evidence"),
        "no_claims":sum_valid("no_claims"),
        "generation_skipped":sum_valid("generation_skipped"),
        "citation_links":sum_valid("citation_links"),
        "citation_links_expected":sum_valid("citation_links_to_expected_docs"),
        "claim_count":sum(len(r["generation"]["claims"]) for r in valid),
        "cited_expected_document_recall_valid":ev.mean([r["generation"]["cited_document_metrics"]["recall"] for r in valid]),
        "retrieval_latency_ms":timing([r.get("retrieval_ms") for r in retrieval]),
        "context_generation_latency_ms":timing([r.get("context_generation_ms") for r in valid]),
        "end_to_end_success_ms":timing([r.get("end_to_end_ms") for r in valid]),
        "end_to_end_all_attempts_ms":timing([r.get("end_to_end_ms") for r in rows]),
        "by_category":{k:summarize_group([r for r in rows if r["question_type"]==k])
                       for k in sorted({r["question_type"] for r in rows})}
    }


def fmt(v,pct=False):
    return "—" if v is None else (f"{100*v:.1f}%" if pct else f"{v:,.2f}")


def summary(report):
    a=report["aggregate"]
    p=report.get("profile",{})
    output=[
        "# Frozen held-out enterprise RAG evaluation","",
        f"Run: {report['run_id']} — **{report['status']}**",
        f"Attempts: {a['attempted']}/{N}; retrieval successes: {a['retrieval_ok']}; valid structured answers: {a['valid_outputs']}.",
        f"Generation or retrieval errors: {a['output_errors']}.",
        "", "Configuration: 20 candidates, 5 evidence chunks, 1,536 prompt tokens, 256 completion tokens, no score threshold; frozen development baseline.",
        "", "## Corpus coverage",
        f"- {p.get('chunk_count','—')} chunks across {p.get('chunk_documents','—')} indexed-corpus documents.",
        f"- Expected documents absent from chunk file: {p.get('missing_expected_documents','—')}.",
        f"- Questions with all expected documents present in chunk file: {p.get('all_expected_in_corpus','—')}/{N}.",
        "Chunk-file coverage is not proof of retrievability.","",
        "## Retrieval (macro, all attempted questions; errors score zero)",
        "| Distinct document depth | Hit | Recall | Precision@k | MRR | All expected |","|---:|---:|---:|---:|---:|---:|"]
    for k in DEPTHS:
        r=a["retrieval_macro_all_attempts"][str(k)]
        output.append("| "+str(k)+" | "+" | ".join(fmt(r[key],key!="reciprocal_rank") for key in ("hit","recall","precision_at_k","reciprocal_rank","all_expected"))+" |")
    output.extend(["", "## Generation and citation diagnostics",
                   "| Metric | Result |","|---|---:|",
                   f"| Valid answers | {a['valid_outputs']}/{N} |",
                   f"| Token F1, all attempts | {fmt(a['token_f1_all'],True)} |",
                   f"| Token F1, valid answers | {fmt(a['token_f1_valid'],True)} |",
                   f"| Exact token match, all attempts | {fmt(a['exact_match_all'],True)} |",
                   f"| Strict literal fact recall, all attempts | {fmt(a['literal_fact_recall_all'],True)} |",
                   f"| Strict literal fact recall, valid outputs | {fmt(a['literal_fact_recall_valid'],True)} |",
                   f"| Context expected-document recall, valid answers | {fmt(a['context_expected_document_recall_valid'],True)} |",
                   f"| Cited expected-document recall, valid answers | {fmt(a['cited_expected_document_recall_valid'],True)} |",
                   f"| Expected-document citation links | {a['citation_links_expected']}/{a['citation_links']} |",
                   f"| Generated claims | {a['claim_count']} |",
                   f"| Insufficient-evidence flags | {a['insufficient_evidence_flags']} |",
                   f"| No-claim answers | {a['no_claims']} |",
                   f"| Skipped generations | {a['generation_skipped']} |","",
                   "Lexical scores, expected-document overlap and structural citations are not factual accuracy. Semantic answer/claim review is pending.","",
                   "## Latency (ms, sequential warm model)",
                   "| Stage | N | Mean | Median | P95 | Max |","|---|---:|---:|---:|---:|---:|"])
    for label,key in (("Retrieval","retrieval_latency_ms"),("Context + generation","context_generation_latency_ms"),("End-to-end successes","end_to_end_success_ms"),("End-to-end all attempts","end_to_end_all_attempts_ms")):
        v=a[key];output.append(f"| {label} | {v['n']} | {fmt(v['mean'])} | {fmt(v['median'])} | {fmt(v['p95'])} | {fmt(v['max'])} |")
    output.extend(["", f"Engine initialization: {fmt(report.get('initialisation_ms'))} ms (separate from per-question timings).",
                   "P95 is nearest-rank, exploratory with only 18 planned questions. Not a load benchmark.","",
                   "## Question categories","| Type | N | Valid | F1 all |","|---|---:|---:|---:|"])
    for k,v in a["by_category"].items():
        output.append(f"| {k} | {v['questions']} | {v['valid_outputs']} | {fmt(v['token_f1_all'],True)} |")
    output.extend(["","## Next: factuality review",
                   "Use review_packet.json to apply the rubric in freeze_manifest.json to every question and claim. This is not a model-driven accuracy score. Do not tune this system on the held-out results.",""])
    return "\n".join(output)


def atomic(path,value):
    ev.atomic_write(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def save(report,dest):
    report["aggregate"]=aggregate(report["questions"])
    atomic(dest/"results.json",report)
    ev.atomic_write(dest/"summary.md",summary(report))


def evaluate_one(engine,row,fn):
    question=row["question"]
    expected=row["expected_doc_ids"]
    out={k:row[k] for k in ("question_id","question_type","question","gold_answer","answer_facts","expected_doc_ids")}
    start=perf_counter()
    try:
        t=perf_counter()
        items=ev.check_retrieval(engine.retrieval_engine.search(question,top_k=20,score_threshold=None),20)
        out["retrieval_ms"]=(perf_counter()-t)*1000
        out["retrieval_status"]="ok"
        out["ranked_candidates"]=[{k:i[k] for k in ("rank","score","document_id","chunk_id")} for i in items]
        out["retrieval"]={str(k):ev.doc_metrics(items,expected,k) for k in DEPTHS}
    except Exception as exc:
        out.update(retrieval_status="error",generation_status="not_run",error_type=type(exc).__name__)
        out["end_to_end_ms"]=(perf_counter()-start)*1000
        return out
    try:
        t=perf_counter()
        result=fn(question,items,engine.llm,engine.config)
        out["context_generation_ms"]=(perf_counter()-t)*1000
        out["generation"]=ev.generation_metrics(result,row)
        out["context"]=ev.context_metrics(result["context"],expected)
        out["generation_status"]="ok"
    except Exception as exc:
        out.update(generation_status="error",error_type=type(exc).__name__)
    out["end_to_end_ms"]=(perf_counter()-start)*1000
    return out


def review_packet(report):
    rows=[]
    for r in report["questions"]:
        item={k:r[k] for k in ("question_id","question_type","question","gold_answer","answer_facts","expected_doc_ids","retrieval_status","generation_status") if k in r}
        if r.get("generation_status")=="ok":
            g=r["generation"]
            item.update(answer=g["answer"],claims=g["claims"],insufficient_evidence=g["insufficient_evidence"],
                        evidence=g["evidence_for_review"])
        else:
            item["error_type"]=r.get("error_type","interrupted")
        rows.append(item)
    return {"run_id":report["run_id"],"status":report["status"],"rubric":RUBRIC,"questions":rows}


def run(resume=False):
    cfg,frozen=frozen_inputs()
    existing=sorted(ROOT.glob("*/freeze_manifest.json"))
    if resume:
        require(len(existing)==1,"Expected exactly one frozen run to resume.")
        dest=existing[0].parent
        prior=json.loads(existing[0].read_text())
        require(prior["frozen"]==frozen,"Frozen inputs changed; do not rerun held-out.")
        report=json.loads((dest/"results.json").read_text())
        require(report["status"] in ("running","interrupted","failed"),"Held-out evaluation already finished; no repeat run permitted.")
    else:
        require(not existing,"Held-out evaluation has already been frozen. Do not rerun; use --resume only for interruption.")
        run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        dest=ROOT/run_id;dest.mkdir(parents=True,exist_ok=False)
        # Write the immutable protocol before reading or hashing the held-out file.
        atomic(dest/"freeze_manifest.json",{"run_id":run_id,"frozen":frozen})
        report={"run_id":run_id,"status":"running","frozen":frozen,"questions":[]}
        save(report,dest)
    records=load_heldout()
    report["profile"]=profile(records)
    ids=[q["question_id"] for q in records]
    require(len(report["questions"])<=N and [q["question_id"] for q in report["questions"]]==ids[:len(report["questions"])],
            "Prior attempt ordering is inconsistent.")
    # A pre-recorded attempt that was interrupted is intentionally never repeated.
    for q in report["questions"]:
        if q.get("generation_status")=="started":
            q.update(retrieval_status="interrupted",generation_status="interrupted",error_type="interrupted_attempt")
    report["status"]="running";save(report,dest)
    from rag_engine import RAGEngine, generate_structured_answer
    print(f"Frozen protocol saved: {dest/'freeze_manifest.json'}",flush=True)
    print(f"Running {N-len(report['questions'])} remaining held-out questions (one attempt each).",flush=True)
    start=perf_counter()
    try:
        with RAGEngine(config=cfg) as engine:
            require(asdict(engine.config)==CONFIG,"Live engine does not use frozen configuration.")
            report.setdefault("initialisation_ms",engine.initialisation_ms)
            for i in range(len(report["questions"]),N):
                row=records[i]
                pending={k:row[k] for k in ("question_id","question_type","question","gold_answer","answer_facts","expected_doc_ids")}
                pending.update(retrieval_status="started",generation_status="started")
                report["questions"].append(pending);save(report,dest)
                report["questions"][-1]=evaluate_one(engine,row,generate_structured_answer)
                save(report,dest)
                print(f"[{i+1}/{N}] {row['question_id']}: {report['questions'][-1]['generation_status']}",flush=True)
        report["status"]="complete" if all(r["generation_status"]=="ok" for r in report["questions"]) else "completed_with_errors"
    except KeyboardInterrupt:
        report["status"]="interrupted"
        print("Interrupted; completed attempts will not be repeated.",flush=True)
    except Exception as exc:
        report["status"]="failed";report["fatal_error_type"]=type(exc).__name__
        print(f"Evaluation stopped: {type(exc).__name__}",flush=True)
    finally:
        report["elapsed_seconds"]=report.get("elapsed_seconds",0)+perf_counter()-start
        save(report,dest)
        atomic(dest/"review_packet.json",review_packet(report))
    print(f"\nEvaluation {report['status']}.\nSummary: {dest/'summary.md'}\nReview: {dest/'review_packet.json'}",flush=True)
    if sys.platform=="darwin":
        subprocess.run(["open",str(dest)],check=False)
    return 0 if report["status"] in ("complete","completed_with_errors") else 1


class Tests(unittest.TestCase):
    def test_empty(self):
        a=aggregate([])
        self.assertEqual(a["attempted"],0);self.assertIsNone(a["token_f1_all"])
    def test_error_denominator(self):
        a=aggregate([{"question_type":"basic","retrieval_status":"error","generation_status":"not_run","end_to_end_ms":50}])
        self.assertEqual(a["output_errors"],1);self.assertEqual(a["token_f1_all"],0)
        self.assertEqual(a["retrieval_macro_all_attempts"]["20"]["recall"],0)
    def test_timing(self):
        self.assertEqual(timing([1,2,3])["p95"],3)
        self.assertEqual(timing([1,2,3])["median"],2)
    def test_invalid_timing(self):
        self.assertEqual(timing([None,float("nan"),-1,5])["n"],1)
    def test_packet_error(self):
        r={"run_id":"test","status":"complete","questions":[{"question_id":"q","generation_status":"error","retrieval_status":"ok","error_type":"Example"}]}
        self.assertEqual(review_packet(r)["questions"][0]["error_type"],"Example")
    def test_no_gold_to_model(self):
        from types import SimpleNamespace
        calls=[]
        item={"rank":1,"score":1.0,"document_id":"d","chunk_id":"c"}
        def search(q,**kw):
            calls.append(q);return {"results":[item],"result_count":1}
        def generation(q,items,llm,config):
            calls.append(q);raise RuntimeError("simulated")
        engine=SimpleNamespace(retrieval_engine=SimpleNamespace(search=search),llm=None,config=None)
        row={"question_id":"q","question_type":"basic","question":"question","gold_answer":"secret-gold",
             "answer_facts":["fact"],"expected_doc_ids":["d"]}
        out=evaluate_one(engine,row,generation)
        self.assertEqual(calls,["question","question"])
        self.assertEqual(out["retrieval_status"],"ok");self.assertEqual(out["generation_status"],"error")
    def test_valid_output_metrics(self):
        from types import SimpleNamespace
        item={"rank":1,"score":1.0,"document_id":"d","chunk_id":"c"}
        def search(q,**kw):
            return {"results":[item],"result_count":1}
        def generation(q,items,llm,config):
            evidence=dict(item,evidence_reference="E1",title="Document",text="18 months.")
            return {"answer":"18 months. [E1]","structured_output":{"claims":[{"text":"18 months.","references":["E1"]}],"insufficient_evidence":False},
                    "context":{"selected_evidence":[evidence],"budget":{"prompt_tokens":100},"statistics":{"rejection_reasons":{}}},
                    "generation_skipped":False,"latency_ms":2.0,"generation":None}
        engine=SimpleNamespace(retrieval_engine=SimpleNamespace(search=search),llm=None,config=None)
        row={"question_id":"q","question_type":"basic","question":"How long?","gold_answer":"18 months.",
             "answer_facts":["18 months."],"expected_doc_ids":["d"]}
        out=evaluate_one(engine,row,generation)
        self.assertEqual(out["generation_status"],"ok")
        a=aggregate([out])
        self.assertEqual(a["token_f1_all"],1)
        self.assertEqual(a["citation_links_expected"],1)
        self.assertEqual(a["context_expected_document_recall_valid"],1)
        self.assertEqual(len(review_packet({"run_id":"fixture","status":"complete","questions":[out]})["questions"][0]["evidence"]),1)
    def test_frozen_config(self):
        self.assertEqual(CONFIG["generation"]["max_new_tokens"],256)
        self.assertIsNone(CONFIG["score_threshold"])
    def test_summary(self):
        a={"run_id":"test","status":"running","questions":[],"aggregate":aggregate([])}
        self.assertIn("0/18",summary(a))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        unittest.main(argv=[sys.argv[0]],exit=True)
    try:
        sys.exit(run(args.resume))
    except (RuntimeError,OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print(f"FINAL EVALUATION STOPPED: {exc}",file=sys.stderr)
        sys.exit(1)
