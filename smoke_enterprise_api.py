"""Run the API against the actual local models, without opening a network port."""
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
from enterprise_api import create_app, SearchResponse, AnswerResponse

QUESTION = "How long is the validity period for the telemetry driven runbook author certification from the operator training bootcamp?"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    start = perf_counter()
    print("Loading one real RAG engine for the API smoke test...", flush=True)
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        health = client.get("/health")
        require(health.status_code == 200 and health.json()["status"] == "ready", "Health check failed.")
        print("  Health: PASSED", flush=True)
        resp = client.post("/v1/search", json={"query": QUESTION, "top_k": 5})
        require(resp.status_code == 200, f"Search request failed (HTTP {resp.status_code}).")
        search = SearchResponse.model_validate(resp.json())
        require(0 < search.result_count == len(search.results) <= 5, "Search result accounting failed.")
        print(f"  Search: PASSED ({search.result_count} results)", flush=True)
        resp = client.post("/v1/answer", json={"question": QUESTION})
        require(resp.status_code == 200, f"Answer request failed (HTTP {resp.status_code}).")
        answer = AnswerResponse.model_validate(resp.json())
        require(bool(answer.answer.strip()), "Empty answer.")
        require(not answer.generation_skipped and bool(answer.sources), "Real generation was not exercised.")
        evidence = {s.reference: s for s in answer.sources}
        require(all(r in evidence for c in answer.claims for r in c.references), "Unknown citation reference.")
        for review in answer.citation_review:
            for citation in review.citations:
                source = evidence[citation.reference]
                require(source.document_id == citation.document_id and source.chunk_id == citation.chunk_id,
                        "Citation provenance mismatch.")
                for span in citation.excerpts:
                    require(0 <= span.start < span.end <= len(source.text)
                            and source.text[span.start:span.end] == span.text, "Incorrect excerpt offsets.")
        print(f"  Answer: PASSED ({len(answer.claims)} claims, {len(answer.sources)} sources)", flush=True)
        require(client.post("/v1/answer", json={"question": " "}).status_code == 422,
                "Request validation failed.")
        print("  Input validation: PASSED", flush=True)
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path("data/evaluation/api_smoke_runs") / run
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "api_smoke_report.json"
    report = {
        "status": "passed", "run_id": run, "api_version": health.json()["version"],
        "engine_initialisation_ms": health.json()["initialisation_ms"],
        "search_results": search.result_count, "search_latency_ms": search.latency_ms,
        "answer_claims": len(answer.claims), "answer_sources": len(answer.sources),
        "answer_latency_ms": answer.latency_ms, "insufficient_evidence": answer.insufficient_evidence,
        "citation_review_mode": answer.citation_review_mode,
        "quality_evaluation": "Not performed; smoke test validates API structure and wiring only.",
        "held_out_questions_used": False, "elapsed_seconds": perf_counter() - start,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Real-model API smoke test: PASSED\nReport: {path}")


if __name__ == "__main__":
    main()
