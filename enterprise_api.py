"""Loopback-only development API for the existing enterprise-search RAG engine.

Launch: python -m uvicorn enterprise_api:app --host 127.0.0.1 --port 8000 --workers 1
This API has no authentication; do not bind it to a public or LAN interface.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager, contextmanager
import logging
import math
import traceback
from threading import Lock
from time import perf_counter
from typing import Annotated, Any, Callable

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse

from citation_audit import CitationAudit
from service_monitor import ServiceMonitor, MetricsMiddleware

API_VERSION = "0.1.0"
MAX_BODY_BYTES = 64 * 1024
MAX_QUERY_CHARS = 4000
MAX_RESULTS = 20
logger = logging.getLogger("enterprise_api")

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                        max_length=MAX_QUERY_CHARS, strict=True)]
Filter = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                         max_length=300, strict=True)]


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_type: Filter | None = None
    document_id: Filter | None = None


class SearchRequest(Filters):
    query: Query
    top_k: Annotated[int, Field(strict=True, ge=1, le=MAX_RESULTS)] = 5


class AnswerRequest(Filters):
    question: Query


class HealthResponse(BaseModel):
    status: str
    version: str
    mode: str
    busy: bool
    initialisation_ms: float


class Evidence(BaseModel):
    reference: str | None = None
    chunk_id: str
    document_id: str
    title: str
    source: str
    document_types: list[str]
    character_start: int
    character_end: int
    text: str
    rank: int
    reranker_score: float
    cited: bool = False


class SearchResponse(BaseModel):
    query: str
    result_count: int
    results: list[Evidence]
    latency_ms: dict[str, float]


class Claim(BaseModel):
    text: str
    references: list[str]


class Excerpt(BaseModel):
    start: int
    end: int
    text: str
    missing_quantity_tokens: list[str]


class CitationReview(BaseModel):
    reference: str
    document_id: str
    chunk_id: str
    assessment: str
    excerpts: list[Excerpt]
    absent_passage_quantity_tokens: list[str]


class ClaimReview(BaseModel):
    claim_index: int
    citations: list[CitationReview]


class AnswerResponse(BaseModel):
    question: str
    answer: str
    claims: list[Claim]
    insufficient_evidence: bool
    generation_skipped: bool
    sources: list[Evidence]
    citation_review: list[ClaimReview]
    citation_review_mode: str = "advisory_exact_excerpts_only"
    latency_ms: dict[str, float]


class LimitBody:
    """Bound request bytes before JSON parsing; only POST API routes need bodies."""
    def __init__(self, app, max_bytes=MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        lengths = [value for name, value in scope.get("headers", []) if name.lower() == b"content-length"]
        if lengths:
            try:
                declared = int(lengths[0])
                if len(lengths) != 1 or declared < 0:
                    raise ValueError
            except (ValueError, TypeError):
                await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
                return
            if declared > self.max_bytes:
                await JSONResponse({"detail": "Request body too large."}, status_code=413)(scope, receive, send)
                return
        data = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            if event["type"] != "http.request":
                continue
            piece = event.get("body", b"")
            if len(data) + len(piece) > self.max_bytes:
                await JSONResponse({"detail": "Request body too large."}, status_code=413)(scope, receive, send)
                return
            data.extend(piece)
            if not event.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(data), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def evidence_view(item: dict[str, Any], cited_refs: set[str] | None = None) -> Evidence:
    ref = item.get("evidence_reference")
    # Deliberately exclude file_path, raw model metadata and internal prompts.
    score = item["reranker_score"] if "reranker_score" in item else item["score"]
    if not math.isfinite(score):
        raise ValueError("Nonfinite search score.")
    start, end = item["character_start"], item["character_end"]
    if start < 0 or end-start != len(item["text"]):
        raise ValueError("Invalid evidence offsets.")
    return Evidence(reference=ref, chunk_id=item["chunk_id"], document_id=item["document_id"],
        title=item["title"], source=item["source"], document_types=item["document_types"],
        character_start=start, character_end=end, text=item["text"], rank=item["rank"],
        reranker_score=score, cited=bool(cited_refs and ref in cited_refs))


def latency_view(raw: dict, elapsed: float) -> dict[str, float]:
    out = {}
    if isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(key, str) and type(val) in (int, float) and math.isfinite(val) and val >= 0:
                out[key] = float(val)
    out["api_total"] = elapsed
    return out


class EnterpriseService:
    """One reusable engine, one active inference request, no unbounded model queue."""
    def __init__(self, engine, executor):
        self.engine = engine
        self.executor = executor
        self.lock = Lock()
        # Deliberately keep experimental NLI out of the default API path.
        self.auditor = CitationAudit()

    @contextmanager
    def active_request(self):
        if not self.lock.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="The local AI engine is busy. Retry shortly.",
                                headers={"Retry-After": "2"})
        try:
            yield
        finally:
            self.lock.release()

    def run(self, operation, req):
        # Claim the slot on the caller thread before scheduling work. The engine
        # itself is opened, queried and closed on one dedicated worker thread.
        with self.active_request():
            return self.executor.submit(operation, req).result()

    def search(self, req: SearchRequest) -> SearchResponse:
        start = perf_counter()
        try:
            raw = self.engine.retrieval_engine.search(req.query, top_k=req.top_k,
                document_id=req.document_id, document_type=req.document_type,
                score_threshold=self.engine.config.score_threshold)
        except ValueError:
            raise HTTPException(422, "Invalid search query or document filters.") from None
        results = [evidence_view(item) for item in raw["results"]]
        if raw["result_count"] != len(results) or len(results) > req.top_k:
            raise RuntimeError("Search result accounting mismatch.")
        return SearchResponse(query=req.query, result_count=len(results), results=results,
            latency_ms=latency_view(raw.get("latency_ms", {}), (perf_counter()-start)*1000))

    def answer(self, req: AnswerRequest) -> AnswerResponse:
        start = perf_counter()
        try:
            raw = self.engine.answer(req.question, document_id=req.document_id, document_type=req.document_type)
        except ValueError:
            raise HTTPException(422, "Invalid question or document filters.") from None
        claims = [Claim(**c) for c in raw["structured_output"]["claims"]]
        cited = {r for claim in claims for r in claim.references}
        sources = [evidence_view(item, cited) for item in raw["context"]["selected_evidence"]]
        refs = [e.reference for e in sources]
        if len(refs) != len(set(refs)) or None in refs or not cited.issubset(set(refs)):
            raise RuntimeError("Citation mapping inconsistent.")
        # The audit is structural/advisory only. It never changes the answer or citations.
        reviews = self.auditor.audit_response(raw)
        view = []
        for claim in reviews["claims"]:
            citations = []
            for item in claim["citations"]:
                excerpts = [Excerpt(start=s["start"], end=s["end"], text=s["text"],
                                    missing_quantity_tokens=s["missing_quantity_tokens"])
                            for s in item["spans"]]
                citations.append(CitationReview(reference=item["reference"], document_id=item["document_id"],
                    chunk_id=item["chunk_id"], assessment=item["assessment"]["status"],
                    excerpts=excerpts, absent_passage_quantity_tokens=item["absent_passage_quantity_tokens"]))
            view.append(ClaimReview(claim_index=claim["claim_index"], citations=citations))
        return AnswerResponse(question=req.question, answer=raw["answer"], claims=claims,
            insufficient_evidence=raw["structured_output"]["insufficient_evidence"],
            generation_skipped=raw["generation_skipped"], sources=sources, citation_review=view,
            latency_ms=latency_view(raw.get("latency_ms", {}), (perf_counter()-start)*1000))


def log_local_failure(operation, exc):
    # Log only exception classes and stack locations (not messages, paths,
    # source code, questions, documents or model prompts).
    chain = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        frames = traceback.extract_tb(exc.__traceback__)
        location = " -> ".join(f"{f.name}:{f.lineno}" for f in frames[-5:])
        chain.append(f"{type(exc).__name__} ({location})")
        exc = exc.__cause__ or exc.__context__
    logger.error("%s operation failed: %s", operation, " | ".join(chain))


def real_engine_factory():
    from rag_engine import RAGEngine
    return RAGEngine()


def create_app(engine_factory: Callable = real_engine_factory,
               allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        # SQLite and other local stores can be thread-affine. Own their entire
        # lifecycle on one dedicated worker, not the ASGI or requestpool thread.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="enterprise-rag") as executor:
            def open_engine():
                stack = ExitStack()
                try:
                    engine = stack.enter_context(engine_factory())
                    return stack, EnterpriseService(engine, executor)
                except BaseException:
                    stack.close()
                    raise

            stack, owned_service = await asyncio.wrap_future(executor.submit(open_engine))
            app.state.service = owned_service
            try:
                yield
            finally:
                app.state.service = None
                await asyncio.wrap_future(executor.submit(stack.close))

    app = FastAPI(title="Enterprise Search & RAG API", version=API_VERSION,
        description="Local development API for enterprise retrieval, grounded generation and advisory citation excerpts. "
                    "No authentication; loopback only. Citations are not semantically verified.",
        lifespan=lifespan)
    app.state.service = None
    monitor = ServiceMonitor()
    app.state.monitor = monitor
    app.add_middleware(LimitBody)
    app.add_middleware(MetricsMiddleware, monitor=monitor)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    def service(request: Request) -> EnterpriseService:
        s = request.app.state.service
        if s is None:
            raise HTTPException(503, "Local AI engine is not ready.")
        return s

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        s = service(request)
        return HealthResponse(status="ready", version=API_VERSION, mode="local-development",
            busy=s.lock.locked(), initialisation_ms=float(s.engine.initialisation_ms))

    @app.get("/metrics")
    def metrics(request: Request):
        s = service(request)
        return {**monitor.snapshot(), "engine_busy": s.lock.locked(),
                "engine_initialisation_ms": float(s.engine.initialisation_ms)}

    @app.post("/v1/search", response_model=SearchResponse)
    def search(req: SearchRequest, request: Request):
        try:
            s = service(request)
            result = s.run(s.search, req)
            request.state.monitor_detail = {"latency_ms": result.latency_ms}
            return result
        except HTTPException:
            raise
        except Exception as exc:
            log_local_failure("Search", exc)
            raise HTTPException(500, "Search failed. Inspect local application logs.") from None

    @app.post("/v1/answer", response_model=AnswerResponse)
    def answer(req: AnswerRequest, request: Request):
        try:
            s = service(request)
            result = s.run(s.answer, req)
            request.state.monitor_detail = {"latency_ms": result.latency_ms,
                "insufficient_evidence": result.insufficient_evidence, "generation_skipped": result.generation_skipped}
            return result
        except HTTPException:
            raise
        except Exception as exc:
            log_local_failure("Answer", exc)
            raise HTTPException(500, "Answer generation failed. Try a narrower question.") from None

    return app


app = create_app()
