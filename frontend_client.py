"""Strict, local-only HTTP client for the enterprise API; standard library only."""
from __future__ import annotations
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

BASE = "http://127.0.0.1:8000"
MAX_RESPONSE = 8 * 1024 * 1024
QUERY_MAX = 4000


class FrontendError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise FrontendError("The local API returned an unexpected redirect.")


def require(ok, message="Unexpected response from the local API."):
    if not ok:
        raise FrontendError(message)


def request(path, payload=None, timeout=300):
    require(path in ("/health", "/v1/search", "/v1/answer", "/metrics"), "Unsupported API route.")
    req = Request(BASE + path, data=None if payload is None else json.dumps(payload).encode("utf-8"),
                  headers={"Accept": "application/json", "Content-Type": "application/json"},
                  method="GET" if payload is None else "POST")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE + 1)
            require(len(raw) <= MAX_RESPONSE, "Local API response exceeds the size limit.")
            data = json.loads(raw)
    except HTTPError as exc:
        messages = {422: "The API rejected the question or filters. Check your input.",
                    503: "The AI engine is busy or starting. Try again shortly.",
                    413: "The request is too large."}
        code = exc.code
        exc.close()
        raise FrontendError(messages.get(code, f"Local API request failed (HTTP {code}). Check the Terminal logs.")) from None
    except (URLError, OSError, TimeoutError):
        raise FrontendError("The local API is unavailable or timed out. Start or restart the local application.") from None
    except (UnicodeError, json.JSONDecodeError):
        raise FrontendError("The local API returned invalid JSON.") from None
    require(isinstance(data, dict))
    return data


def text(value):
    return isinstance(value, str)


def integer(value):
    return type(value) is int


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def filters(document_type=None, document_id=None):
    output = {}
    for key, value in (("document_type", document_type), ("document_id", document_id)):
        if value is not None:
            require(text(value) and len(value.strip()) <= 300, "Invalid document filter.")
            if value.strip():
                output[key] = value.strip()
    return output


def query(value):
    require(text(value) and 0 < len(value.strip()) <= QUERY_MAX, "Enter a question of 1–4000 characters.")
    return value.strip()


def valid_latency(data):
    require(isinstance(data, dict) and all(text(k) and number(v) and v >= 0 for k, v in data.items()))


def evidence(item, reference_required=False):
    require(isinstance(item, dict))
    for key in ("title", "document_id", "chunk_id", "source", "text"):
        require(text(item.get(key)) and bool(item[key].strip()))
    require(isinstance(item.get("document_types"), list) and all(text(x) for x in item["document_types"]))
    require(integer(item.get("rank")) and item["rank"] > 0)
    require(number(item.get("reranker_score")))
    require(type(item.get("cited")) is bool)
    start, end = item.get("character_start"), item.get("character_end")
    require(integer(start) and integer(end) and 0 <= start < end and end-start == len(item["text"]))
    require(text(item.get("reference")) and bool(item["reference"]) if reference_required else
            item.get("reference") is None or text(item["reference"]))


def health():
    data = request("/health", timeout=3)
    require(data.get("status") == "ready" and data.get("mode") == "local-development" and
            type(data.get("busy")) is bool and text(data.get("version")) and
            number(data.get("initialisation_ms")) and data["initialisation_ms"] >= 0)
    return data


def search(question, top_k=5, document_type=None, document_id=None):
    question = query(question)
    require(integer(top_k) and 1 <= top_k <= 20, "Select between 1 and 20 results.")
    data = request("/v1/search", {"query": question, "top_k": top_k,
                                  **filters(document_type, document_id)})
    require(data.get("query") == question and isinstance(data.get("results"), list) and
            integer(data.get("result_count")) and 0 <= data["result_count"] == len(data["results"]) <= top_k)
    for item in data["results"]:
        evidence(item)
    valid_latency(data.get("latency_ms"))
    return data


def answer(question, document_type=None, document_id=None):
    question = query(question)
    data = request("/v1/answer", {"question": question, **filters(document_type, document_id)})
    require(data.get("question") == question and text(data.get("answer")) and bool(data["answer"].strip()))
    require(type(data.get("insufficient_evidence")) is bool and type(data.get("generation_skipped")) is bool)
    require(data.get("citation_review_mode") == "advisory_exact_excerpts_only")
    for key in ("claims", "sources", "citation_review"):
        require(isinstance(data.get(key), list))
    for item in data["sources"]:
        evidence(item, True)
    refs = {s["reference"]: s for s in data["sources"]}
    require(len(refs) == len(data["sources"]))
    for claim in data["claims"]:
        require(isinstance(claim, dict) and text(claim.get("text")) and
                isinstance(claim.get("references"), list) and all(text(r) and r in refs for r in claim["references"]))
    for review in data["citation_review"]:
        require(isinstance(review, dict) and integer(review.get("claim_index")) and
                0 <= review["claim_index"] < len(data["claims"]) and isinstance(review.get("citations"), list))
        for citation in review["citations"]:
            require(isinstance(citation, dict) and text(citation.get("reference")) and citation["reference"] in refs)
            source = refs[citation["reference"]]
            require(citation.get("document_id") == source["document_id"] and citation.get("chunk_id") == source["chunk_id"])
            require(citation["reference"] in data["claims"][review["claim_index"]]["references"])
            require(text(citation.get("assessment")) and isinstance(citation.get("excerpts"), list) and
                    isinstance(citation.get("absent_passage_quantity_tokens"), list) and
                    all(text(x) for x in citation["absent_passage_quantity_tokens"]))
            for span in citation["excerpts"]:
                require(isinstance(span, dict) and integer(span.get("start")) and integer(span.get("end")) and
                        0 <= span["start"] < span["end"] <= len(source["text"]) and
                        span.get("text") == source["text"][span["start"]:span["end"]] and
                        isinstance(span.get("missing_quantity_tokens"), list) and
                        all(text(x) for x in span["missing_quantity_tokens"]))
    valid_latency(data.get("latency_ms"))
    return data

def monitoring():
    data = request("/metrics", timeout=3)
    require(data.get("schema_version") == 1 and data.get("scope") == "process_local_since_startup")
    for key in ("uptime_seconds", "process_cpu_seconds", "engine_initialisation_ms"):
        require(number(data.get(key)) and data[key] >= 0)
    require(data.get("peak_rss_mib") is None or (number(data["peak_rss_mib"]) and data["peak_rss_mib"] >= 0))
    require(type(data.get("engine_busy")) is bool)
    for key in ("active_requests", "peak_active_requests", "latency_window", "event_window"):
        require(integer(data.get(key)) and data[key] >= 0)
    require(1 <= data["latency_window"] <= 100 and 1 <= data["event_window"] <= 50)
    require(data["active_requests"] <= data["peak_active_requests"])
    routes = data.get("routes")
    require(isinstance(routes, dict) and set(routes) == {"/v1/search", "/v1/answer"})
    groups = {"success", "client_error", "unavailable", "server_error", "other", "aborted"}
    for route, row in routes.items():
        require(isinstance(row, dict))
        for key in ("started", "active", "completed", "insufficient_evidence", "generation_skipped"):
            require(integer(row.get(key)) and row[key] >= 0)
        counts = row.get("outcomes")
        require(isinstance(counts, dict) and set(counts) == groups and
                all(integer(v) and v >= 0 for v in counts.values()))
        require(row["completed"] == sum(counts.values()) and row["started"] == row["completed"] + row["active"])
        require(row["insufficient_evidence"] <= counts["success"] and row["generation_skipped"] <= counts["success"])
        lat = row.get("successful_latency_ms")
        require(isinstance(lat, dict) and integer(lat.get("count")) and lat["count"] == counts["success"])
        require(integer(lat.get("recent_sample_count")) and
                lat["recent_sample_count"] == min(lat["count"], data["latency_window"]))
        for k in ("mean", "max", "recent_p50", "recent_p95"):
            require((lat.get(k) is None and lat["count"] == 0) or (number(lat.get(k)) and lat[k] >= 0))
        valid_latency(row.get("component_mean_ms"))
        require(set(row["component_mean_ms"]).issubset(
            {"api_total","retrieval","context_construction","context_and_generation","model_generation","total"}))
    require(sum(row["active"] for row in routes.values()) == data["active_requests"])
    recent = data.get("recent_requests")
    require(isinstance(recent, list) and len(recent) <= data["event_window"])
    for event in recent:
        require(isinstance(event, dict) and event.get("route") in routes and event.get("outcome") in groups)
        require(text(event.get("request_id")) and len(event["request_id"]) == 32 and
                all(c in "0123456789abcdef" for c in event["request_id"]))
        require(text(event.get("completed_at")) and len(event["completed_at"]) <= 64 and
                number(event.get("elapsed_ms")) and event["elapsed_ms"] >= 0)
        status = event.get("status")
        require(status is None or (integer(status) and 100 <= status <= 599))
    return data
