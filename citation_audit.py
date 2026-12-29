#!/usr/bin/env python3
"""Step 26.3 — reusable evidence-span audit and local development pilot.

No new model download, no dependency changes, no production answer filtering.
All candidate quotes are exact slices of the cited passage.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest
import unicodedata

NLI_REPORT = Path("data/evaluation/nli_citation_runs/20261229T113234903752Z/results.json")
NLI_SHA = "c1085c3e423647dc30829ad0f1bbb5f42e72d9f3422a1b44c67d007b56b40341"
TOP_SPANS = 3
MAX_SPAN_CHARS = 650
THRESHOLDS = (.5, .7, .8, .9, .95)
STOP = frozenset("a an and are as at be been being by for from had has have how in is it its of on or should that the their them then there these this those to was were what when which who will with would".split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokens(text):
    words = re.findall(r"[\w]+", unicodedata.normalize("NFKC", text).casefold())
    return {w for w in words if w not in STOP and len(w) > 1}


def quantities(text):
    """Lexical review hints only; no unit conversion or logical relation inference."""
    s = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    # Preserve named numeric identifiers (Q2, P95, SEV-2) as distinct from bare numbers.
    pattern = r"(?<!\w)(?:q[1-4]|p(?:50|90|95|99)|sev[- ]?\d+|\d+(?:[.,]\d+)?(?:\s*%)?|\d+)(?!\d)"
    return {re.sub(r"\s+", "", x) for x in re.findall(pattern, s)}


def trimmed(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    return start,end


def split_long(text, start, end, limit):
    """Word-bounded, overlapping chunks for unusually long unsplit text."""
    while end-start>limit:
        cut = text.rfind(" ", start+limit//2, start+limit+1)
        if cut < 0:
            cut = start+limit
        a,b = trimmed(text,start,cut)
        if b>a:
            yield a,b
        # Preserve some neighboring context, but advance strictly.
        start = max(start+1,cut-80)
        next_space = text.find(" ",start,cut)
        if next_space!=-1:
            start=next_space+1
    a,b=trimmed(text,start,end)
    if b>a:
        yield a,b


def span_candidates(passage, limit=MAX_SPAN_CHARS):
    require(isinstance(passage,str) and passage.strip(),"Passage must be nonempty text.")
    require(type(limit) is int and limit >= 100,"Invalid span character limit.")
    boundaries=[0]+[m.end() for m in re.finditer(r"\n+|(?<=[.!?])\s+",passage)]+[len(passage)]
    segments=[]
    for a,b in zip(boundaries,boundaries[1:]):
        a,b=trimmed(passage,a,b)
        if b>a:
            segments.extend(split_long(passage,a,b,limit))
    seen=set()
    for i,(start,end) in enumerate(segments):
        for j in range(i,min(i+3,len(segments))):
            finish=segments[j][1]
            if finish-start>limit:
                break
            if (start,finish) not in seen:
                seen.add((start,finish))
                yield {"start":start,"end":finish,"text":passage[start:finish]}


def rank_spans(claim, passage, top_k=TOP_SPANS):
    require(isinstance(claim,str) and claim.strip(),"Claim must be nonempty text.")
    require(type(top_k) is int and 1<=top_k<=10,"Invalid top_k.")
    query=tokens(claim)
    qnums=quantities(claim)
    candidates=list(span_candidates(passage))
    frequency=Counter(w for span in candidates for w in tokens(span["text"]))
    # IDF weights emphasize distinctive terms; numbers get a small separate boost.
    weights={w:1+math.log((len(candidates)+1)/(frequency[w]+1)) for w in query}
    denom=sum(weights.values())
    for s in candidates:
        sw=tokens(s["text"])
        coverage=sum(weights[w] for w in query & sw)/denom if denom else 0.
        present=qnums & quantities(s["text"])
        numeric=len(present)/len(qnums) if qnums else 0.
        precision=len(query & sw)/len(sw) if sw else 0.
        s.update({"coverage":coverage,"precision":precision,"numeric_overlap":numeric,
                  "missing_quantity_tokens":sorted(qnums-quantities(s["text"])),
                  "rank_score":.7*coverage+.2*numeric+.1*precision})
    candidates.sort(key=lambda s:(-s["rank_score"],s["end"]-s["start"],s["start"]))
    selected=[]
    for s in candidates:
        # Avoid spending all three slots on nearly identical neighboring windows.
        if any(max(0,min(s["end"],t["end"])-max(s["start"],t["start"]))/
               max(1,max(s["end"]-s["start"],t["end"]-t["start"]))>.85 for t in selected):
            continue
        selected.append(s)
        if len(selected)>=top_k:break
    return selected


def verdict_signal(spans, threshold=.8, numeric_guard=True):
    """Review candidates only. Does not assert factuality or alter an answer."""
    require(isinstance(threshold,(int,float)) and not isinstance(threshold,bool)
            and math.isfinite(threshold) and .0<=threshold<=1.,"Invalid score threshold.")
    ok=[s for s in spans if s.get("nli",{}).get("status")=="ok"]
    entail=[s for s in ok if s["nli"]["label"]=="entailment"
            and s["nli"]["scores"]["entailment"]>=threshold
            and (not numeric_guard or not s["missing_quantity_tokens"])]
    conflict=[s for s in ok if s["nli"]["label"]=="contradiction"
              and s["nli"]["scores"]["contradiction"]>=threshold]
    if entail and conflict:status="competing_signals"
    elif entail:status="support_candidate"
    elif conflict:status="contradiction_candidate"
    else:status="review_required"
    return {"status":status,"support_candidates":len(entail),"contradiction_candidates":len(conflict)}


class CitationAudit:
    """Reusable advisory-only citation audit with optional injected NLI scorer.

    scorer must expose score(claim, passage, title="") and return NLI scores.
    Without a scorer, exact ranked excerpts and lexical diagnostics still work.
    This class never rewrites text, drops a citation, claims semantic verification,
    or uses gold answers / expected document IDs.
    """
    def __init__(self,scorer=None,top_k=TOP_SPANS):
        require(type(top_k) is int and 1<=top_k<=10,"Invalid span count.")
        self.scorer=scorer
        self.top_k=top_k

    def audit_pair(self,claim,passage,title=""):
        spans=rank_spans(claim,passage,self.top_k)
        for span in spans:
            require(passage[span["start"]:span["end"]]==span["text"],"Span offset invariant failed.")
            if self.scorer is not None:
                try:
                    pred=self.scorer.score(claim,span["text"],"")
                    require(isinstance(pred,dict),"Invalid classifier response.")
                    if pred.get("status")=="ok":
                        scores=pred.get("scores",{})
                        require(set(scores)=={"entailment","contradiction","neutral"}
                                and all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in scores.values())
                                and abs(sum(scores.values())-1)<1e-5
                                and pred.get("label") in scores
                                and scores[pred["label"]]==max(scores.values()),"Invalid classifier scores.")
                    span["nli"]=pred
                except Exception as exc:
                    span["nli"]={"status":"review_required","reason":f"{type(exc).__name__}: {exc}"}
        return {"title":title,"spans":spans,"absent_passage_quantity_tokens":sorted(quantities(claim)-quantities(passage)),
                "assessment":verdict_signal(spans),"advisory_only":True}

    def audit_response(self,result):
        output=result["structured_output"]
        evidence=result["context"]["selected_evidence"]
        by_ref={}
        for e in evidence:
            ref=e["evidence_reference"]
            require(ref not in by_ref,"Duplicate evidence reference.")
            by_ref[ref]=e
        claims=[]
        for i,claim in enumerate(output["claims"]):
            refs=claim["references"]
            require(isinstance(refs,list) and refs and len(set(refs))==len(refs),"Invalid claim references.")
            audits=[]
            for ref in refs:
                require(ref in by_ref,"Unknown citation reference.")
                e=by_ref[ref]
                a=self.audit_pair(claim["text"],e["text"],e.get("title",""))
                # offsets are relative to the exact cited chunk, not the whole document.
                a.update({"reference":ref,"document_id":e["document_id"],"chunk_id":e["chunk_id"]})
                audits.append(a)
            claims.append({"claim_index":i,"claim":claim["text"],"citations":audits})
        return {"advisory_only":True,"claims":claims,"insufficient_evidence":output["insufficient_evidence"]}


def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def evaluate_sweep(rows,threshold,guard):
    count=tp=fp=conflicting=0
    for row in rows:
        if "audit" not in row:continue
        count+=1
        signal=verdict_signal(row["audit"]["spans"],threshold,guard)["status"]
        predicted=signal=="support_candidate"
        true=row["reference_label"]=="supported"
        tp+=bool(predicted and true)
        fp+=bool(predicted and not true)
        conflicting+=signal=="competing_signals"
    positives=sum(r["reference_label"]=="supported" and "audit" in r for r in rows)
    return {"threshold":threshold,"numeric_guard":guard,"count":count,"true_support":tp,
            "false_support":fp,"supported_reference":positives,"non_supported_reference":count-positives,
            "competing_signals":conflicting,"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/positives if positives else None}


def aggregate(report):
    real=[c for c in report["cases"] if c["group"]=="real_selected"]
    controls=[c for c in report["cases"] if c["group"]=="synthetic_contradiction"]
    links=[p for p in report["links"] if "audit" in p]
    return {"processed_links":len(links),
            "all_link_assessment_counts":dict(Counter(p["audit"]["assessment"]["status"] for p in links)),
            "span_count":sum(len(p["audit"]["spans"]) for p in links),
            "span_classifier_review_count":sum(s.get("nli",{}).get("status")!="ok" for p in links for s in p["audit"]["spans"]),
            "real_sweep":[evaluate_sweep(real,t,g) for t in THRESHOLDS for g in (False,True)],
            "control_sweep":[evaluate_sweep(controls,t,g) for t in THRESHOLDS for g in (False,True)]}


def pct(x):return "—" if x is None else f"{x:.1%}"


def summary(report):
    a=report["aggregate"]
    lines=["# Step 26.3 — Citation evidence span audit", "",
           f"Run: {report['run_id']} — **{report['status']}**.",
           "No held-out questions accessed; no production answers or citations modified.",
           "", "## Method",
           "Rank up to three nonredundant exact spans per cited passage by lexical and numeric overlap. "
           "Each span is either one segment or a contiguous window of neighboring segments; char offsets are validated. "
           "Score the short span alone as NLI premise and full generated claim as hypothesis. "
           "Use score thresholds only as diagnostics. A high contradiction and entailment signal together means review, "
           "not automatic acceptance or rejection. The title remains metadata and is not prepended to the NLI input.",
           "", "## All baseline citation links",
           f"- Processed: {a['processed_links']}/111.",
           f"- Exact spans: {a['span_count']}; classifier review/error flags: {a['span_classifier_review_count']}.",
           f"- At 0.80 with lexical quantity guard: {a['all_link_assessment_counts']}.",
           "- These counts are unlabelled diagnostic results, not benchmark accuracy.",
           "", "## Calibration threshold sweep",
           "Comparison uses the previously selected 20 provisional real pairs and four synthetic altered claims. "
           "The earlier whole-passage NLI model detected 0/8 supported examples at every tested threshold.",
           "", "| Score ≥ | Quantity guard | True support (real) | False support (real) | False support (controls) | Precision (real) |",
           "|---:|---|---:|---:|---:|---:|"]
    for r,c in zip(a["real_sweep"],a["control_sweep"]):
        lines.append(f"| {r['threshold']:.2f} | {'yes' if r['numeric_guard'] else 'no'} | "
                     f"{r['true_support']}/{r['supported_reference']} | {r['false_support']}/{r['non_supported_reference']} | "
                     f"{c['false_support']}/{c['non_supported_reference']} | {pct(r['precision'])} |")
    lines+=["", "## Case details at 0.80 with quantity guard", "",
            "| Case | Reference | Advisory assessment | Best span entailment |", "|---|---|---|---:|"]
    for c in report["cases"]:
        if "audit" in c:
            spans=c["audit"]["spans"]
            scores=[s["nli"]["scores"]["entailment"] for s in spans if s.get("nli",{}).get("status")=="ok"]
            lines.append(f"| {c['case_id']} | {c['reference_label']} | {c['audit']['assessment']['status']} | {pct(max(scores) if scores else None)} |")
    lines+=["", "## Limitations",
            "- Exact excerpts are mechanically verified by offsets, not semantically verified facts.",
            "- A single span may omit surrounding qualifications; title/scope can matter. Quantity matching cannot establish relationships or units.",
            "- A multi-passage claim may require combined evidence; partial evidence can be useful.",
            "- Max-over-spans selects promising evidence but may inflate false support; selected examples are not independent validation.",
            "- No automatic gating. Keep all original answers and citations visible; use this only as an advisory review signal.",
            "- The reusable CitationAudit class also works with no classifier and can provide exact excerpts for the application."]
    if report.get("fatal_error"):lines+=["",report["fatal_error"]]
    return "\n".join(lines)+"\n"


def checkpoint(report,dest):
    report["aggregate"]=aggregate(report)
    for name,content in (("summary.md",summary(report)),("results.json",json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))):
        tmp=dest/(name+".tmp")
        tmp.write_text(content,encoding="utf-8")
        tmp.replace(dest/name)


def run():
    from evaluate_nli_citations import NLIVerifier, MODEL_DIR, WEIGHTS_SHA256, REVISION, FILES
    require(file_sha(NLI_REPORT)==NLI_SHA,"Prior NLI artifact differs from the reviewed run.")
    prior=json.loads(NLI_REPORT.read_text())
    require(prior["status"]=="complete" and len(prior["links"])==111 and len(prior["cases"])==24
            and prior["held_out_accessed"] is False,"Unexpected prior report.")
    manifest=json.loads((MODEL_DIR/"integrity_manifest.json").read_text())
    require(manifest["revision"]==REVISION and manifest["weights_sha256"]==WEIGHTS_SHA256
            and manifest==prior["model"],"NLI model manifest differs from reviewed run.")
    for f in FILES:
        require(file_sha(MODEL_DIR/f)==manifest["files"][f],f"Model integrity failure: {f}")
    require(file_sha(MODEL_DIR/"model.safetensors")==WEIGHTS_SHA256,"Published weights mismatch.")
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest=Path("data/evaluation/citation_span_runs")/run_id
    dest.mkdir(parents=True,exist_ok=False)
    report={"run_id":run_id,"status":"running","prior_nli_sha256":NLI_SHA,"held_out_accessed":False,
            "model":manifest,"links":prior["links"],"cases":prior["cases"]}
    checkpoint(report,dest)
    started=time.perf_counter()
    try:
        auditor=CitationAudit(NLIVerifier())
        by_id={}
        for i,p in enumerate(report["links"],1):
            if i==1 or i%10==0 or i==len(report["links"]):print(f"[{i}/111] Auditing cited evidence spans",flush=True)
            p["audit"]=auditor.audit_pair(p["claim"],p["passage"],p["title"])
            by_id[p["case_id"]]=p["audit"]
            if i%10==0:checkpoint(report,dest)
        for c in report["cases"]:
            c["audit"]=by_id[c["case_id"]] if c["group"]=="real_selected" else auditor.audit_pair(c["claim"],c["passage"],c["title"])
        report["status"]="completed_with_review_flags" if any(s.get("nli",{}).get("status")!="ok" for p in report["links"]+report["cases"] for s in p["audit"]["spans"]) else "complete"
    except KeyboardInterrupt:report["status"]="interrupted"
    except Exception as exc:
        report["status"]="failed";report["fatal_error"]=f"{type(exc).__name__}: {exc}"
    finally:
        report["elapsed_seconds"]=time.perf_counter()-started
        checkpoint(report,dest)
    print(f"Span audit {report['status']}.\nSummary: {dest/'summary.md'}\nFull results: {dest/'results.json'}",flush=True)
    if sys.platform=="darwin":subprocess.run(["open",str(dest)],check=False)
    return 0 if report["status"] in ("complete","completed_with_review_flags") else 1


class Tests(unittest.TestCase):
    def test_exact_span_offsets(self):
        p="Title\n\nCertificate is valid for 18 months. Next: refresher."
        spans=rank_spans("Certificate is valid for 18 months.",p)
        self.assertTrue(spans)
        self.assertTrue(all(p[s["start"]:s["end"]]==s["text"] for s in spans))
        self.assertIn("18 months",spans[0]["text"])
    def test_long_text(self):
        p="x"*1500
        candidates=list(span_candidates(p))
        self.assertTrue(all(0<len(s["text"])<=MAX_SPAN_CHARS for s in candidates))
        self.assertEqual(max(s["end"] for s in candidates),len(p))
    def test_quantity_tokens(self):
        self.assertEqual(quantities("Beta Q2 and P95: 99.95 %"),{"q2","p95","99.95%"})
    def test_missing_quantity(self):
        a=CitationAudit().audit_pair("valid for 18 months","valid for 12 months")
        self.assertEqual(a["absent_passage_quantity_tokens"],["18"])
        self.assertEqual(a["assessment"]["status"],"review_required")
    def test_advisory_mode(self):
        a=CitationAudit().audit_pair("120 seconds","The TTL is 120 seconds.")
        self.assertTrue(a["advisory_only"])
        self.assertEqual(a["assessment"]["status"],"review_required")
    def test_support_vs_conflict(self):
        def s(label,missing=[]):
            scores={"entailment":.05,"contradiction":.05,"neutral":.05};scores[label]=.9
            return {"missing_quantity_tokens":missing,"nli":{"status":"ok","label":label,"scores":scores}}
        self.assertEqual(verdict_signal([s("entailment")])["status"],"support_candidate")
        self.assertEqual(verdict_signal([s("entailment",["30"])])["status"],"review_required")
        self.assertEqual(verdict_signal([s("entailment"),s("contradiction")])["status"],"competing_signals")
    def test_reference_integrity(self):
        result={"structured_output":{"claims":[{"text":"120 seconds","references":["E1"]}],"insufficient_evidence":False},
                "context":{"selected_evidence":[{"evidence_reference":"E1","text":"TTL is 120 seconds.",
                                                 "chunk_id":"c1","document_id":"d1"}]}}
        a=CitationAudit().audit_response(result)
        self.assertEqual(a["claims"][0]["citations"][0]["chunk_id"],"c1")
        result["structured_output"]["claims"][0]["references"]=["E2"]
        with self.assertRaises(ValueError):CitationAudit().audit_response(result)
    def test_bad_classifier(self):
        class Broken:
            def score(self,*args):return {"status":"ok","label":"entailment","scores":{"entailment":float("nan")}}
        a=CitationAudit(Broken()).audit_pair("a claim","evidence for a claim")
        self.assertEqual(a["spans"][0]["nli"]["status"],"review_required")
    def test_sweep_false_support(self):
        scores={"entailment":.9,"contradiction":.05,"neutral":.05}
        row={"reference_label":"contradicted","audit":{"spans":[{"missing_quantity_tokens":[],
              "nli":{"status":"ok","label":"entailment","scores":scores}}]}}
        self.assertEqual(evaluate_sweep([row],.8,True)["false_support"],1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():sys.exit(1)
    if not args.self_test:
        try:sys.exit(run())
        except (ValueError,OSError,ImportError,KeyError) as exc:
            print(f"Preflight failed: {exc}",file=sys.stderr);sys.exit(1)
