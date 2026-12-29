#!/usr/bin/env python3
"""Step 26.2 — independent local NLI citation classifier pilot.

Uses existing PyTorch/Transformers (no pip changes), pinned public model files,
and the reviewed baseline. Model files download once; inference stays local.
No production code, held-out data, or Git commits are changed.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest

import verify_rag_citations as pilot

REPO = "cross-encoder/nli-MiniLM2-L6-H768"
REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
WEIGHTS_SHA256 = "ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35"
MODEL_DIR = Path("models/nli_minilm2")
FILES = ("config.json", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "model.safetensors", "README.md")
LABELS = ("contradiction", "entailment", "neutral")
MAP = {"supported": "entailment", "partially_supported": "neutral",
       "insufficient_evidence": "neutral", "contradicted": "contradiction"}
PILOT_PATH = Path("data/evaluation/citation_verification_runs/20261229T111401183665Z/results.json")
PILOT_SHA = "d1f92b8321e3e18a27168f65f64190cade30efc38fc62125a91bac9f851e9ddb"
MAX_TOKENS = 512
THRESHOLDS = (.5, .7, .8, .9, .95)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_model():
    # Do not put any model weights in a tracked repository path.
    ignored = subprocess.run(["git", "check-ignore", "-q", str(MODEL_DIR / "model.safetensors")])
    require(ignored.returncode == 0, "NLI model path is not Git-ignored. Stop before downloading.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MODEL_DIR / "integrity_manifest.json"
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        require(manifest["revision"] == REVISION and manifest["repo"] == REPO
                and set(manifest["files"]) == set(FILES), "Unexpected existing model manifest.")
    for name in FILES:
        path = MODEL_DIR / name
        if path.exists():
            require(path.is_file() and path.stat().st_size > 0, f"Invalid existing model file: {name}")
            if manifest:
                require(sha(path) == manifest["files"][name], f"Checksum mismatch: {name}")
            elif name == "model.safetensors":
                require(sha(path) == WEIGHTS_SHA256, "Existing model weights checksum mismatch.")
            else:
                # Existing metadata without a manifest is not accepted on trust.
                # It is downloaded afresh from the pinned revision to a temporary path.
                pass
            if manifest or name == "model.safetensors":
                continue
        part = path.with_suffix(path.suffix + ".part")
        print(f"Downloading pinned {name} ...", flush=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        cmd = ["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
               "--output", str(part), url]
        if name == "model.safetensors" and part.exists():
            cmd[1:1] = ["--continue-at", "-"]
        subprocess.run(cmd, check=True)
        require(part.stat().st_size > 0, f"Empty download: {name}")
        if name == "model.safetensors":
            require(sha(part) == WEIGHTS_SHA256, "Downloaded model weights SHA-256 mismatch.")
        part.replace(path)
    require(sha(MODEL_DIR/"model.safetensors") == WEIGHTS_SHA256, "Model weight integrity failed.")
    hashes = {f: sha(MODEL_DIR / f) for f in FILES}
    manifest = {"repo": REPO, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256, "files": hashes,
                "note": "Weights checked against published SHA-256; metadata pinned to revision and locally hashed."}
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(manifest_path)
    return manifest


def classify(probabilities):
    require(set(probabilities) == set(LABELS), "Unexpected NLI labels.")
    require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                for v in probabilities.values()), "Invalid NLI score.")
    require(abs(sum(probabilities.values())-1.0) < 1e-5, "NLI scores do not sum to one.")
    return max(LABELS, key=lambda name: probabilities[name])


def support_signal(result, threshold, numeric_guard=False):
    """Diagnostic only: no model output accepted as verified fact."""
    if result.get("status") != "ok":
        return False
    return (result["label"] == "entailment" and result["scores"]["entailment"] >= threshold
            and (not numeric_guard or not result["diagnostics"]["numeric_tokens_absent"]))


class NLIVerifier:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), local_files_only=True, trust_remote_code=False, use_safetensors=True)
        require(self.model.config.model_type == "roberta", "Unexpected NLI model architecture.")
        require(tuple(self.model.config.id2label[i].lower() for i in range(3)) == LABELS,
                "NLI label mapping differs from verified model config.")
        self.model.to("cpu")
        self.model.eval()

    def score(self, claim, passage, title=""):
        started = time.perf_counter()
        # Title supplies scope, but is not a replacement for supporting passage text.
        # The question, reference labels, expected answers and gold IDs are not inputs.
        premise = f"{title}\n{passage}" if title else passage
        d = pilot.diagnostics(claim, passage)
        try:
            require(isinstance(claim, str) and claim.strip() and isinstance(passage, str) and passage.strip(),
                    "Claim and passage must be nonempty text.")
            batch = self.tokenizer(premise, claim, truncation=False, return_tensors="pt")
            n = batch["input_ids"].shape[1]
            if n > MAX_TOKENS:
                return {"status": "review_required", "reason": "pair exceeds 512-token input; no truncation",
                        "token_count": n, "diagnostics": d, "latency_ms": (time.perf_counter()-started)*1000}
            with self.torch.inference_mode():
                logits = self.model(**batch).logits
                require(tuple(logits.shape) == (1, 3), "Unexpected model output shape.")
                values = self.torch.softmax(logits[0], dim=0).tolist()
            scores = dict(zip(LABELS, values))
            return {"status": "ok", "label": classify(scores), "scores": scores,
                    "token_count": n, "diagnostics": d, "latency_ms": (time.perf_counter()-started)*1000}
        except Exception as exc:
            return {"status": "review_required", "reason": f"{type(exc).__name__}: {exc}",
                    "diagnostics": d, "latency_ms": (time.perf_counter()-started)*1000}


def metrics(rows):
    matrix = {k: {v: 0 for v in (*LABELS, "review_required")} for k in LABELS}
    for row in rows:
        prediction = row["nli"].get("label", "review_required")
        matrix[MAP[row["reference_label"]]][prediction] += 1
    valid = sum(row["nli"]["status"] == "ok" for row in rows)
    correct = sum(matrix[k][k] for k in LABELS)
    return {"count": len(rows), "valid": valid, "agreement": correct/len(rows) if rows else None,
            "matrix": matrix}


def sweep(rows, threshold, guard):
    tp = fp = tn = fn = 0
    for row in rows:
        y = row["reference_label"] == "supported"
        pred = support_signal(row["nli"], threshold, guard)
        tp += y and pred
        fp += not y and pred
        tn += not y and not pred
        fn += y and not pred
    return {"threshold": threshold, "numeric_guard": guard, "true_support": tp, "false_support": fp,
            "not_supported_reference": tn+fp, "supported_reference": tp+fn,
            "recall": tp/(tp+fn) if tp+fn else None, "precision": tp/(tp+fp) if tp+fp else None}


def aggregate(report):
    real = [c for c in report["cases"] if c["group"] == "real_selected" and "nli" in c]
    controls = [c for c in report["cases"] if c["group"] == "synthetic_contradiction" and "nli" in c]
    all_links = [c["nli"] for c in report["links"] if "nli" in c]
    return {"real": metrics(real), "controls": metrics(controls),
            "real_sweep": [sweep(real, t, g) for t in THRESHOLDS for g in (False, True)],
            "control_sweep": [sweep(controls, t, g) for t in THRESHOLDS for g in (False, True)],
            "all_link_count": len(all_links),
            "all_link_labels": dict(Counter(r.get("label", "review_required") for r in all_links)),
            "all_links_nli80_numeric_clear": sum(support_signal(r, .8, True) for r in all_links)}


def pc(x):
    return "—" if x is None else f"{x:.1%}"


def make_summary(report):
    a = report["aggregate"]
    lines = ["# Step 26.2 — Independent NLI citation pilot", "",
             f"Run: {report['run_id']} — **{report['status']}**.",
             f"Model: {REPO}, revision `{REVISION}`.",
             f"Published weight SHA-256: `{WEIGHTS_SHA256}`.",
             "Inference is local CPU; no production config or held-out data changed.",
             "", "## Method",
             "Premise is cited passage plus its title; hypothesis is the generated claim. "
             "No question, expected IDs, answer labels or gold answers are passed to the classifier. "
             "No truncation: pairs over 512 input tokens are review-required. The three NLI labels "
             "are entailment, contradiction and neutral. For provisional reference comparison only, "
             "partially_supported and insufficient_evidence are collapsed to neutral. "
             "Softmax values are uncalibrated classifier scores, not proof of factual truth.",
             "", "## Runtime sanity checks"]
    for s in report["sanity"]:
        lines.append(f"- {s['expected']}: {s['nli'].get('label', 'review_required')}")
    lines += ["", "## Provisional reference comparisons",
              "| Group | Classified | 3-way label agreement |", "|---|---:|---:|"]
    for k in ("real", "controls"):
        r = a[k]
        lines.append(f"| {k} | {r['valid']}/{r['count']} | {pc(r['agreement'])} |")
    for k in ("real", "controls"):
        lines += ["", f"### {k} confusion matrix", "| Reference | Contradiction | Entailment | Neutral | Review |",
                  "|---|---:|---:|---:|---:|"]
        for label, values in a[k]["matrix"].items():
            lines.append("| "+label+" | "+" | ".join(str(values[v]) for v in (*LABELS, "review_required"))+" |")
    lines += ["", "## Diagnostic support thresholds (not deployment rules)",
              "| Score ≥ | Numeric guard | True support (real) | False support (real) | False support (controls) | Support precision (real) |",
              "|---:|---|---:|---:|---:|---:|"]
    for r,c in zip(a["real_sweep"],a["control_sweep"]):
        lines.append(f"| {r['threshold']:.2f} | {'yes' if r['numeric_guard'] else 'no'} | "
                     f"{r['true_support']}/{r['supported_reference']} | "
                     f"{r['false_support']}/{r['not_supported_reference']} | "
                     f"{c['false_support']}/{c['not_supported_reference']} | {pc(r['precision'])} |")
    lines += ["", "## All baseline links — unlabelled diagnostic scoring",
              f"- Processed: {a['all_link_count']}/111.",
              f"- Classifier label counts: {a['all_link_labels']}.",
              f"- Entailment at ≥0.80 and no absent numeric tokens: {a['all_links_nli80_numeric_clear']}.",
              "- These counts are not accuracy measurements because all 111 links lack independent support labels.",
              "", "## Case detail", "| Case | Reference | NLI | Entailment score |", "|---|---|---|---:|"]
    for c in report["cases"]:
        if "nli" in c:
            n = c["nli"]
            lines.append(f"| {c['case_id']} | {c['reference_label']} | {n.get('label', 'review_required')} | {pc(n.get('scores',{}).get('entailment'))} |")
    lines += ["", "## Limitations and next decision",
              "- The classifier was trained on general NLI sentence pairs, not this enterprise citation benchmark; "
              "long passages, quantities, code identifiers and scope may be difficult.",
              "- Partial support may be useful in a multi-citation claim; do not interpret neutral as a false answer.",
              "- Selected assistant-reviewed examples and four synthetic controls are a small, non-independent calibration sample.",
              "- A numeric mismatch is a heuristic; it can indicate a unit conversion, alternative formatting or a missing fact.",
              "- No automatic filtering has been applied. Keep evidence and uncertainty visible for human review.",
              "- Do not publish raw cases or model weights in Git."]
    if report.get("fatal_error"):
        lines += ["", report["fatal_error"]]
    return "\n".join(lines)+"\n"


def checkpoint(report, dest):
    report["aggregate"] = aggregate(report)
    for name, content in (("results.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)),
                          ("summary.md", make_summary(report))):
        target = dest/name
        temp = target.with_suffix(target.suffix+".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(target)


def run():
    require(Path("rag_engine.py").exists(), "Run from enterprise-search project root.")
    require(sha(PILOT_PATH) == PILOT_SHA, "Citation pilot artifact changed.")
    pairs = pilot.load_pairs(pilot.BASE_PATH)
    cases = pilot.make_cases(pairs)
    original = json.loads(PILOT_PATH.read_text())
    require([x["case_id"] for x in original["cases"]] == [x["case_id"] for x in cases],
            "Reference pilot case identities changed.")
    import torch
    import transformers
    import safetensors
    capacity = shutil.disk_usage(".").free
    require(capacity >= 750*1024**2 or (MODEL_DIR/"model.safetensors").is_file(),
            "At least 750 MB free storage is required for download and validation.")
    # Existing baseline models and packages remain unchanged.
    manifest = download_model()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = Path("data/evaluation/nli_citation_runs")/run_id
    dest.mkdir(parents=True, exist_ok=False)
    links = [{**p, "case_id": f"{key[0]}:{key[1]}:{key[2]}"} for key,p in pairs.items()]
    report = {"run_id": run_id, "status": "running", "model": manifest, "held_out_accessed": False,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "safetensors": safetensors.__version__},
              "sanity": [], "cases": cases, "links": links}
    checkpoint(report, dest)
    started = time.perf_counter()
    try:
        engine = NLIVerifier()
        for p,h,y in (
            ("A black cat is sleeping on the sofa.", "A cat is sleeping.", "entailment"),
            ("A black cat is sleeping on the sofa.", "No cat is sleeping.", "contradiction"),
            ("A black cat is sleeping on the sofa.", "The cat belongs to Alice.", "neutral"),
        ):
            report["sanity"].append({"premise": p, "claim": h, "expected": y, "nli": engine.score(h,p)})
        by_id = {}
        for i, link in enumerate(links,1):
            if i==1 or i%10==0 or i==len(links):
                print(f"[{i}/{len(links)}] Scoring citation links", flush=True)
            link["nli"] = engine.score(link["claim"], link["passage"], link["title"])
            by_id[link["case_id"]] = link["nli"]
            if i%10==0:
                checkpoint(report,dest)
        for c in cases:
            c["nli"] = by_id[c["case_id"]] if c["group"] == "real_selected" else engine.score(c["claim"],c["passage"],c["title"])
        report["status"] = "completed_with_review_flags" if any(r["nli"]["status"]!="ok" for r in links+cases) else "complete"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report["status"] = "failed"
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["elapsed_seconds"] = time.perf_counter()-started
        checkpoint(report,dest)
    print(f"NLI pilot {report['status']}.\nSummary: {dest/'summary.md'}\nFull results: {dest/'results.json'}",flush=True)
    if sys.platform=="darwin":
        subprocess.run(["open",str(dest)],check=False)
    return 0 if report["status"] in ("complete","completed_with_review_flags") else 1


class Tests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(MAP["partially_supported"], "neutral")
        self.assertEqual(MAP["insufficient_evidence"], "neutral")
    def test_classification(self):
        self.assertEqual(classify({"contradiction": .05,"entailment": .9,"neutral": .05}),"entailment")
        with self.assertRaises(ValueError):
            classify({"contradiction": float("nan"),"entailment": .9,"neutral": .05})
    def test_guard(self):
        r={"status":"ok","label":"entailment","scores":{"entailment":.95},"diagnostics":{"numeric_tokens_absent":["30"]}}
        self.assertTrue(support_signal(r,.9,False))
        self.assertFalse(support_signal(r,.9,True))
        self.assertFalse(support_signal({"status":"review_required"},.5))
    def test_threshold(self):
        r={"status":"ok","label":"entailment","scores":{"entailment":.75},"diagnostics":{"numeric_tokens_absent":[]}}
        self.assertTrue(support_signal(r,.7,True))
        self.assertFalse(support_signal(r,.8,True))
    def test_metrics(self):
        rows=[{"reference_label":"partially_supported","nli":{"status":"ok","label":"neutral"}},
              {"reference_label":"supported","nli":{"status":"review_required"}}]
        self.assertEqual(metrics(rows)["agreement"],.5)
    def test_false_support(self):
        r={"reference_label":"contradicted","nli":{"status":"ok","label":"entailment",
               "scores":{"entailment":.95},"diagnostics":{"numeric_tokens_absent":[]}}}
        self.assertEqual(sweep([r],.8,True)["false_support"],1)
    def test_weight_hash(self):
        self.assertEqual(len(WEIGHTS_SHA256),64)
        self.assertEqual(len(REVISION),40)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if not unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful():
        sys.exit(1)
    if not args.self_test:
        try:
            sys.exit(run())
        except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
            print(f"Preflight failed: {exc}",file=sys.stderr)
            sys.exit(1)
