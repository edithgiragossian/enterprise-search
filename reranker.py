
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import json
import math
import time

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import torch

from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from hybrid_search import HybridSearchEngine

from verify_reranker import (
    MODEL_NAME,
    MODEL_REVISION,
    EXPECTED_WEIGHTS_SHA256,
    MAX_LENGTH,
    ALLOWED_FILES,
)


DEFAULT_CANDIDATE_DEPTH = 20
DEFAULT_BATCH_SIZE = 1
DEFAULT_TOP_K = 5

DEFAULT_SEMANTIC_DEPTH = 20
DEFAULT_KEYWORD_DEPTH = 20

MAX_CANDIDATE_DEPTH = 100
MAX_BATCH_SIZE = 32
MAX_QUERY_CHARACTERS = 10000


class RerankingError(RuntimeError):
    """Raised when reranking cannot complete safely."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_integer(value, name, minimum, maximum):
    require(
        type(value) is int,
        f"{name} must be an integer.",
    )

    require(
        minimum <= value <= maximum,
        f"{name} must be between "
        f"{minimum} and {maximum}.",
    )

    return value


def validate_threshold(value):
    if value is None:
        return None

    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool),
        "Score threshold must be numeric.",
    )

    require(
        math.isfinite(value),
        "Score threshold must be finite.",
    )

    return float(value)


def validate_query(query):
    require(
        isinstance(query, str),
        "Query must be a string.",
    )

    query = query.strip()

    require(
        bool(query),
        "Query cannot be empty.",
    )

    require(
        len(query) <= MAX_QUERY_CHARACTERS,
        "Query exceeds the character limit.",
    )

    return query


def validate_candidates(candidates):
    require(
        isinstance(candidates, list),
        "Candidates must be a list.",
    )

    require(
        len(candidates) <= MAX_CANDIDATE_DEPTH,
        "Too many reranking candidates.",
    )

    seen = set()

    required_fields = (
        "rank",
        "score",
        "chunk_id",
        "document_id",
        "title",
        "text",
    )

    for expected_rank, candidate in enumerate(
        candidates,
        start=1,
    ):
        require(
            isinstance(candidate, dict),
            "Each candidate must be a dictionary.",
        )

        for field in required_fields:
            require(
                field in candidate,
                f"Candidate is missing field: {field}",
            )

        chunk_id = candidate["chunk_id"]

        require(
            isinstance(chunk_id, str)
            and bool(chunk_id.strip()),
            "Invalid chunk ID.",
        )

        require(
            chunk_id not in seen,
            f"Duplicate candidate: {chunk_id}",
        )

        require(
            type(candidate["rank"]) is int
            and candidate["rank"] == expected_rank,
            "Candidate ranks must be contiguous.",
        )

        score = candidate["score"]

        require(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score),
            "Invalid original retrieval score.",
        )

        for field in ("document_id", "title", "text"):
            require(
                isinstance(candidate[field], str)
                and bool(candidate[field].strip()),
                f"Invalid candidate {field}.",
            )

        seen.add(chunk_id)


def rank_candidates(
    candidates,
    scores,
    top_k,
    score_threshold=None,
):
    validate_candidates(candidates)

    validate_integer(
        top_k,
        "top_k",
        1,
        MAX_CANDIDATE_DEPTH,
    )

    threshold = validate_threshold(
        score_threshold
    )

    require(
        len(candidates) == len(scores),
        "Candidate and score counts differ.",
    )

    ranked = []

    for candidate, score in zip(
        candidates,
        scores,
    ):
        require(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score),
            "Invalid reranking score.",
        )

        result = deepcopy(candidate)

        result["original_rank"] = candidate["rank"]
        result["original_score"] = candidate["score"]

        result["rrf_rank"] = candidate["rank"]
        result["rrf_score"] = candidate["score"]

        result["reranker_score"] = float(score)
        result["score"] = float(score)

        ranked.append(result)

    ranked.sort(
        key=lambda item: (
            -item["reranker_score"],
            item["original_rank"],
            item["chunk_id"],
        )
    )

    if threshold is not None:
        ranked = [
            item
            for item in ranked
            if item["reranker_score"] >= threshold
        ]

    selected = ranked[:top_k]

    for rank, item in enumerate(
        selected,
        start=1,
    ):
        item["rank"] = rank

        item["rank_change"] = (
            item["original_rank"] - rank
        )

    return selected


class CrossEncoderReranker:

    def __init__(
        self,
        batch_size=DEFAULT_BATCH_SIZE,
        max_length=MAX_LENGTH,
    ):
        self.batch_size = validate_integer(
            batch_size,
            "batch_size",
            1,
            MAX_BATCH_SIZE,
        )

        self.max_length = validate_integer(
            max_length,
            "max_length",
            32,
            MAX_LENGTH,
        )

        self.tokenizer = None
        self.model = None
        self.closed = True

        start = time.perf_counter()

        try:
            self._load_model()

            self.closed = False

        except BaseException:
            self.close()
            raise

        self.initialisation_ms = (
            time.perf_counter() - start
        ) * 1000

    def _load_model(self):
        model_path = Path(
            snapshot_download(
                repo_id=MODEL_NAME,
                revision=MODEL_REVISION,
                allow_patterns=ALLOWED_FILES,
                local_files_only=True,
                token=False,
            )
        )

        weights_path = (
            model_path / "model.safetensors"
        )

        require(
            weights_path.is_file(),
            "Cached safetensors weights are missing.",
        )

        require(
            sha256_file(weights_path)
            == EXPECTED_WEIGHTS_SHA256,
            "Reranker weight checksum mismatch.",
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=False,
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
        )

        self.model.to("cpu")
        self.model.eval()

        require(
            self.model.config.num_labels == 1,
            "Expected one relevance score per pair.",
        )

        require(
            self.model.config.max_position_embeddings
            >= self.max_length,
            "Unsupported model sequence length.",
        )

        require(
            all(
                parameter.device.type == "cpu"
                for parameter
                in self.model.parameters()
            ),
            "Model must execute entirely on CPU.",
        )

        self.weights_sha256 = (
            EXPECTED_WEIGHTS_SHA256
        )

    def validate_query_budget(self, query):
        query = validate_query(query)

        query_tokens = len(
            self.tokenizer.encode(
                query,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
        )

        special_tokens = (
            self.tokenizer.num_special_tokens_to_add(
                pair=True
            )
        )

        passage_budget = (
            self.max_length
            - query_tokens
            - special_tokens
        )

        require(
            passage_budget >= 1,
            "Query leaves no token budget "
            "for the candidate passage.",
        )

        return {
            "query_tokens": query_tokens,
            "special_tokens": special_tokens,
            "passage_token_budget": passage_budget,
        }

    def score(self, query, candidates):
        if self.closed:
            raise RuntimeError(
                "Reranker is closed."
            )

        start = time.perf_counter()

        query = validate_query(query)

        validate_candidates(candidates)

        budget = self.validate_query_budget(query)

        scores = []
        pair_token_counts = []

        tokenisation_ms = 0.0
        inference_ms = 0.0

        for offset in range(
            0,
            len(candidates),
            self.batch_size,
        ):
            batch = candidates[
                offset:offset + self.batch_size
            ]

            passages = [
                candidate["text"]
                for candidate in batch
            ]

            token_start = time.perf_counter()

            untruncated = self.tokenizer(
                [query] * len(batch),
                passages,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                verbose=False,
            )

            pair_token_counts.extend(
                len(ids)
                for ids in untruncated["input_ids"]
            )

            inputs = self.tokenizer(
                [query] * len(batch),
                passages,
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            )

            tokenisation_ms += (
                time.perf_counter() - token_start
            ) * 1000

            require(
                inputs["input_ids"].shape[1]
                <= self.max_length,
                "Model token limit exceeded.",
            )

            inference_start = time.perf_counter()

            try:
                with torch.inference_mode():
                    logits = self.model(
                        **inputs
                    ).logits

            except Exception as exc:
                raise RerankingError(
                    "Cross-encoder inference failed."
                ) from exc

            inference_ms += (
                time.perf_counter()
                - inference_start
            ) * 1000

            require(
                tuple(logits.shape)
                == (len(batch), 1),
                "Unexpected model output shape.",
            )

            batch_scores = (
                logits.squeeze(-1).tolist()
            )

            require(
                all(
                    math.isfinite(score)
                    for score in batch_scores
                ),
                "Nonfinite model score detected.",
            )

            scores.extend(batch_scores)

        require(
            len(scores) == len(candidates),
            "Incomplete reranking output.",
        )

        truncated_pairs = sum(
            length > self.max_length
            for length in pair_token_counts
        )

        return {
            "scores": scores,
            "candidate_count": len(candidates),
            "query_token_count": (
                budget["query_tokens"]
            ),
            "passage_token_budget": (
                budget["passage_token_budget"]
            ),
            "pair_token_counts": pair_token_counts,
            "truncated_pairs": truncated_pairs,
            "latency_ms": {
                "tokenisation": tokenisation_ms,
                "inference": inference_ms,
                "total": (
                    time.perf_counter() - start
                ) * 1000,
            },
        }

    def close(self):
        self.closed = True
        self.model = None
        self.tokenizer = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError(
                "Reranker is closed."
            )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()

        return False


class RerankedSearchEngine:

    def __init__(
        self,
        candidate_depth=DEFAULT_CANDIDATE_DEPTH,
        batch_size=DEFAULT_BATCH_SIZE,
        semantic_depth=DEFAULT_SEMANTIC_DEPTH,
        keyword_depth=DEFAULT_KEYWORD_DEPTH,
        rrf_k=60,
        semantic_weight=1.0,
        keyword_weight=1.0,
        max_length=MAX_LENGTH,
    ):
        self.candidate_depth = validate_integer(
            candidate_depth,
            "candidate_depth",
            1,
            MAX_CANDIDATE_DEPTH,
        )

        self.semantic_depth = validate_integer(
            semantic_depth,
            "semantic_depth",
            1,
            MAX_CANDIDATE_DEPTH,
        )

        self.keyword_depth = validate_integer(
            keyword_depth,
            "keyword_depth",
            1,
            MAX_CANDIDATE_DEPTH,
        )

        require(
            self.candidate_depth
            <= self.semantic_depth
            + self.keyword_depth,
            "Reranking depth exceeds the combined "
            "retrieval candidate limit.",
        )

        self.batch_size = validate_integer(
            batch_size,
            "batch_size",
            1,
            MAX_BATCH_SIZE,
        )

        self.max_length = validate_integer(
            max_length,
            "max_length",
            32,
            MAX_LENGTH,
        )

        self.closed = True
        self.hybrid_engine = None
        self.reranker = None

        self._resources = ExitStack()

        start = time.perf_counter()

        try:
            self.hybrid_engine = (
                self._resources.enter_context(
                    HybridSearchEngine(
                        semantic_depth=(
                            self.semantic_depth
                        ),
                        keyword_depth=(
                            self.keyword_depth
                        ),
                        rrf_k=rrf_k,
                        semantic_weight=(
                            semantic_weight
                        ),
                        keyword_weight=(
                            keyword_weight
                        ),
                    )
                )
            )

            self.reranker = (
                self._resources.enter_context(
                    CrossEncoderReranker(
                        batch_size=self.batch_size,
                        max_length=self.max_length,
                    )
                )
            )

            self.closed = False

        except BaseException:
            self.close()
            raise

        self.initialisation_ms = (
            time.perf_counter() - start
        ) * 1000

    def search(
        self,
        query,
        top_k=DEFAULT_TOP_K,
        document_type=None,
        document_id=None,
        score_threshold=None,
    ):
        if self.closed:
            raise RuntimeError(
                "Reranked search engine is closed."
            )

        start = time.perf_counter()

        query = validate_query(query)

        validate_integer(
            top_k,
            "top_k",
            1,
            self.candidate_depth,
        )

        threshold = validate_threshold(
            score_threshold
        )

        self.reranker.validate_query_budget(
            query
        )

        retrieval_start = time.perf_counter()

        try:
            hybrid_response = (
                self.hybrid_engine.search(
                    query,
                    top_k=self.candidate_depth,
                    document_type=document_type,
                    document_id=document_id,
                )
            )

        except ValueError:
            raise

        except Exception as exc:
            raise RerankingError(
                "Hybrid candidate retrieval failed."
            ) from exc

        retrieval_ms = (
            time.perf_counter() - retrieval_start
        ) * 1000

        candidates = hybrid_response["results"]

        validate_candidates(candidates)

        require(
            len(candidates)
            <= self.candidate_depth,
            "Hybrid engine returned too many "
            "candidates.",
        )

        require(
            hybrid_response["result_count"]
            == len(candidates),
            "Hybrid candidate count mismatch.",
        )

        reranking_start = time.perf_counter()

        scoring_response = self.reranker.score(
            query,
            candidates,
        )

        ranking_start = time.perf_counter()

        results = rank_candidates(
            candidates,
            scoring_response["scores"],
            top_k=top_k,
            score_threshold=threshold,
        )

        ranking_ms = (
            time.perf_counter() - ranking_start
        ) * 1000

        reranking_ms = (
            time.perf_counter() - reranking_start
        ) * 1000

        unique_documents = {
            result["document_id"]
            for result in results
        }

        threshold_rejected = (
            sum(
                score < threshold
                for score
                in scoring_response["scores"]
            )
            if threshold is not None
            else 0
        )

        response = {
            "query": query,
            "retrieval_strategy": (
                "hybrid_cross_encoder"
            ),
            "score_type": (
                "cross_encoder_raw_logit"
            ),
            "top_k": top_k,
            "result_count": len(results),
            "unique_document_count": (
                len(unique_documents)
            ),
            "model": {
                "name": MODEL_NAME,
                "revision": MODEL_REVISION,
                "weights_sha256": (
                    EXPECTED_WEIGHTS_SHA256
                ),
                "device": "cpu",
                "max_length": self.max_length,
            },
            "parameters": {
                "candidate_depth": (
                    self.candidate_depth
                ),
                "batch_size": self.batch_size,
                "semantic_depth": (
                    self.semantic_depth
                ),
                "keyword_depth": (
                    self.keyword_depth
                ),
                "score_threshold": threshold,
                "hybrid": (
                    hybrid_response["parameters"]
                ),
            },
            "filters": (
                hybrid_response["filters"]
            ),
            "candidate_statistics": {
                "hybrid": (
                    hybrid_response[
                        "candidate_statistics"
                    ]
                ),
                "reranked_candidates": (
                    len(candidates)
                ),
                "threshold_rejected": (
                    threshold_rejected
                ),
                "returned_candidates": (
                    len(results)
                ),
                "truncated_pairs": (
                    scoring_response[
                        "truncated_pairs"
                    ]
                ),
            },
            "token_statistics": {
                "query_token_count": (
                    scoring_response[
                        "query_token_count"
                    ]
                ),
                "passage_token_budget": (
                    scoring_response[
                        "passage_token_budget"
                    ]
                ),
                "pair_token_counts": (
                    scoring_response[
                        "pair_token_counts"
                    ]
                ),
            },
            "latency_ms": {
                "hybrid_retrieval": retrieval_ms,
                "reranking": reranking_ms,
                "tokenisation": (
                    scoring_response[
                        "latency_ms"
                    ]["tokenisation"]
                ),
                "inference": (
                    scoring_response[
                        "latency_ms"
                    ]["inference"]
                ),
                "ranking": ranking_ms,
                "total": (
                    time.perf_counter() - start
                ) * 1000,
            },
            "component_latency_ms": {
                "hybrid": (
                    hybrid_response["latency_ms"]
                ),
                "cross_encoder": (
                    scoring_response["latency_ms"]
                ),
            },
            "results": results,
        }

        return response

    def close(self):
        self.closed = True

        try:
            self._resources.close()

        finally:
            self.hybrid_engine = None
            self.reranker = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError(
                "Reranked search engine is closed."
            )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()

        return False


def display_results(response):
    print("\n" + "=" * 75)
    print("CROSS-ENCODER RERANKED RESULTS")
    print("=" * 75)

    print(f"Query: {response['query']}")

    statistics = response[
        "candidate_statistics"
    ]

    print(
        "Candidates reranked: "
        f"{statistics['reranked_candidates']}"
    )

    print(
        "Results returned: "
        f"{response['result_count']}"
    )

    print(
        "Unique documents: "
        f"{response['unique_document_count']}"
    )

    print(
        "Truncated pairs: "
        f"{statistics['truncated_pairs']}"
    )

    for result in response["results"]:
        print("\n" + "-" * 75)

        print(
            f"Rank {result['rank']} | "
            f"Reranker score: "
            f"{result['reranker_score']:.6f}"
        )

        print(
            f"Original RRF rank: "
            f"{result['rrf_rank']}"
        )

        print(
            f"Original RRF score: "
            f"{result['rrf_score']:.8f}"
        )

        print(
            f"Rank change: "
            f"{result['rank_change']:+d}"
        )

        print(f"Title: {result['title']}")

        print(
            f"Document ID: "
            f"{result['document_id']}"
        )

        print(
            f"Chunk ID: {result['chunk_id']}"
        )

        print(
            f"Semantic rank: "
            f"{result.get('semantic_rank')}"
        )

        print(
            f"BM25 rank: "
            f"{result.get('bm25_rank')}"
        )

        print("\n" + result["text"])

    print("\n" + "=" * 75)
    print("LATENCY BREAKDOWN")
    print("=" * 75)

    for name, value in response[
        "latency_ms"
    ].items():
        print(f"{name}: {value:.2f} ms")

    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Local enterprise cross-encoder "
            "reranked retrieval."
        )
    )

    parser.add_argument("--query")

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--candidate-depth",
        type=int,
        default=DEFAULT_CANDIDATE_DEPTH,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--semantic-depth",
        type=int,
        default=DEFAULT_SEMANTIC_DEPTH,
    )

    parser.add_argument(
        "--keyword-depth",
        type=int,
        default=DEFAULT_KEYWORD_DEPTH,
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=MAX_LENGTH,
    )

    parser.add_argument("--document-type")
    parser.add_argument("--document-id")

    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args()

    if args.json and args.query is None:
        parser.error(
            "--json requires --query."
        )

    try:
        with RerankedSearchEngine(
            candidate_depth=args.candidate_depth,
            batch_size=args.batch_size,
            semantic_depth=args.semantic_depth,
            keyword_depth=args.keyword_depth,
            rrf_k=args.rrf_k,
            semantic_weight=args.semantic_weight,
            keyword_weight=args.keyword_weight,
            max_length=args.max_length,
        ) as engine:

            def execute(query):
                response = engine.search(
                    query,
                    top_k=args.top_k,
                    document_type=args.document_type,
                    document_id=args.document_id,
                    score_threshold=(
                        args.score_threshold
                    ),
                )

                if args.json:
                    print(
                        json.dumps(
                            response,
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    )

                else:
                    display_results(response)

            if args.query is not None:
                execute(args.query)
                return

            print(
                "Engine initialisation: "
                f"{engine.initialisation_ms:.2f} ms"
            )

            print(
                "Enter a query, or type "
                "'exit' to finish."
            )

            while True:
                try:
                    query = input("\nQuery: ")

                except (EOFError, KeyboardInterrupt):
                    print("\nSession closed.")
                    break

                if query.strip().casefold() in (
                    "exit",
                    "quit",
                ):
                    break

                try:
                    execute(query)

                except (
                    ValueError,
                    RerankingError,
                ) as exc:
                    print(f"Search error: {exc}")

    except (
        ValueError,
        RerankingError,
    ) as exc:
        parser.exit(
            1,
            f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()
