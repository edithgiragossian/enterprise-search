
import argparse
import json
import math
import time

from contextlib import ExitStack

from semantic_search import SemanticSearchEngine
from keyword_search import KeywordSearchEngine


DEFAULT_RRF_K = 60
DEFAULT_SEMANTIC_DEPTH = 20
DEFAULT_KEYWORD_DEPTH = 20
DEFAULT_TOP_K = 5

DEFAULT_SEMANTIC_WEIGHT = 1.0
DEFAULT_KEYWORD_WEIGHT = 1.0

MAX_CANDIDATE_DEPTH = 100
MAX_TOP_K = 100

SHARED_PAYLOAD_FIELDS = (
    "chunk_id",
    "document_id",
    "title",
    "source",
    "file_path",
    "document_types",
    "chunk_index",
    "character_start",
    "character_end",
    "text",
)


class HybridRetrievalError(RuntimeError):
    """Raised when a retrieval component fails."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_positive_integer(
    value,
    name,
    maximum=None,
):
    require(
        type(value) is int and value > 0,
        f"{name} must be a positive integer.",
    )

    if maximum is not None:
        require(
            value <= maximum,
            f"{name} must not exceed {maximum}.",
        )


def validate_weight(value, name):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0,
        f"{name} must be finite and positive.",
    )


def reciprocal_rank_score(
    rank,
    rrf_k=DEFAULT_RRF_K,
    weight=1.0,
):
    validate_positive_integer(rank, "rank")
    validate_positive_integer(rrf_k, "rrf_k")
    validate_weight(weight, "weight")

    return weight / (rrf_k + rank)


def validate_ranked_results(results, engine_name):
    require(
        isinstance(results, list),
        f"{engine_name} results must be a list.",
    )

    seen = set()

    for expected_rank, result in enumerate(
        results,
        start=1,
    ):
        require(
            isinstance(result, dict),
            f"Invalid {engine_name} result.",
        )

        for field in SHARED_PAYLOAD_FIELDS:
            require(
                field in result,
                f"Missing {engine_name} field: {field}",
            )

        chunk_id = result["chunk_id"]

        require(
            isinstance(chunk_id, str)
            and bool(chunk_id.strip()),
            f"Invalid {engine_name} chunk ID.",
        )

        require(
            chunk_id not in seen,
            f"Duplicate {engine_name} chunk: {chunk_id}",
        )

        require(
            type(result.get("rank")) is int
            and result["rank"] == expected_rank,
            f"Invalid {engine_name} rank sequence.",
        )

        score = result.get("score")

        require(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score),
            f"Invalid {engine_name} score.",
        )

        seen.add(chunk_id)


def validate_shared_payload(
    first,
    second,
):
    for field in SHARED_PAYLOAD_FIELDS:
        require(
            first[field] == second[field],
            (
                f"Source payload mismatch for "
                f"{first['chunk_id']}: {field}"
            ),
        )


def fuse_rankings(
    semantic_results,
    keyword_results,
    rrf_k=DEFAULT_RRF_K,
    semantic_weight=DEFAULT_SEMANTIC_WEIGHT,
    keyword_weight=DEFAULT_KEYWORD_WEIGHT,
):
    validate_positive_integer(rrf_k, "rrf_k")

    validate_weight(
        semantic_weight,
        "semantic_weight",
    )

    validate_weight(
        keyword_weight,
        "keyword_weight",
    )

    validate_ranked_results(
        semantic_results,
        "semantic",
    )

    validate_ranked_results(
        keyword_results,
        "bm25",
    )

    candidates = {}

    rankings = (
        (
            "semantic",
            semantic_results,
            semantic_weight,
        ),
        (
            "bm25",
            keyword_results,
            keyword_weight,
        ),
    )

    for engine_name, results, weight in rankings:
        for result in results:
            chunk_id = result["chunk_id"]

            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    **{
                        field: result[field]
                        for field in SHARED_PAYLOAD_FIELDS
                    },
                    "semantic_rank": None,
                    "semantic_score": None,
                    "semantic_rrf_contribution": 0.0,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "bm25_rrf_contribution": 0.0,
                    "matched_terms": [],
                    "point_id": None,
                }

            candidate = candidates[chunk_id]

            validate_shared_payload(
                candidate,
                result,
            )

            candidate[
                f"{engine_name}_rank"
            ] = result["rank"]

            candidate[
                f"{engine_name}_score"
            ] = result["score"]

            candidate[
                f"{engine_name}_rrf_contribution"
            ] = reciprocal_rank_score(
                result["rank"],
                rrf_k=rrf_k,
                weight=weight,
            )

            if engine_name == "semantic":
                candidate["point_id"] = result.get(
                    "point_id"
                )

            if engine_name == "bm25":
                candidate["matched_terms"] = result.get(
                    "matched_terms",
                    [],
                )

    fused = []

    for candidate in candidates.values():
        candidate["score"] = math.fsum((
            candidate["semantic_rrf_contribution"],
            candidate["bm25_rrf_contribution"],
        ))

        require(
            math.isfinite(candidate["score"])
            and candidate["score"] > 0,
            "Invalid fused score.",
        )

        candidate["retrieved_by"] = []

        if candidate["semantic_rank"] is not None:
            candidate["retrieved_by"].append(
                "semantic"
            )

        if candidate["bm25_rank"] is not None:
            candidate["retrieved_by"].append(
                "bm25"
            )

        candidate["retriever_count"] = len(
            candidate["retrieved_by"]
        )

        fused.append(candidate)

    fused.sort(
        key=lambda result: (
            -result["score"],
            result["chunk_id"],
        )
    )

    for rank, result in enumerate(fused, start=1):
        result["rank"] = rank

    return fused


class HybridSearchEngine:

    def __init__(
        self,
        rrf_k=DEFAULT_RRF_K,
        semantic_depth=DEFAULT_SEMANTIC_DEPTH,
        keyword_depth=DEFAULT_KEYWORD_DEPTH,
        semantic_weight=DEFAULT_SEMANTIC_WEIGHT,
        keyword_weight=DEFAULT_KEYWORD_WEIGHT,
    ):
        validate_positive_integer(
            rrf_k,
            "rrf_k",
        )

        validate_positive_integer(
            semantic_depth,
            "semantic_depth",
            MAX_CANDIDATE_DEPTH,
        )

        validate_positive_integer(
            keyword_depth,
            "keyword_depth",
            MAX_CANDIDATE_DEPTH,
        )

        validate_weight(
            semantic_weight,
            "semantic_weight",
        )

        validate_weight(
            keyword_weight,
            "keyword_weight",
        )

        self.rrf_k = rrf_k
        self.semantic_depth = semantic_depth
        self.keyword_depth = keyword_depth
        self.semantic_weight = float(semantic_weight)
        self.keyword_weight = float(keyword_weight)

        self.semantic_engine = None
        self.keyword_engine = None
        self.closed = True

        self._resources = ExitStack()

        started = time.perf_counter()

        try:
            self.semantic_engine = (
                self._resources.enter_context(
                    SemanticSearchEngine()
                )
            )

            self.keyword_engine = (
                self._resources.enter_context(
                    KeywordSearchEngine()
                )
            )

        except BaseException:
            self._resources.close()
            raise

        self.closed = False

        self.initialisation_ms = (
            time.perf_counter() - started
        ) * 1000

    @staticmethod
    def validate_query(query):
        require(
            isinstance(query, str),
            "Query must be a string.",
        )

        query = query.strip()

        require(
            bool(query),
            "Query must not be empty.",
        )

        require(
            len(query) <= 10000,
            "Query exceeds maximum character length.",
        )

        return query

    @staticmethod
    def validate_filter(value, name):
        if value is None:
            return None

        require(
            isinstance(value, str)
            and bool(value.strip()),
            f"{name} must be a nonempty string.",
        )

        return value.strip()

    def search(
        self,
        query,
        top_k=DEFAULT_TOP_K,
        document_type=None,
        document_id=None,
    ):
        if self.closed:
            raise RuntimeError(
                "Hybrid search engine is closed."
            )

        started = time.perf_counter()

        query = self.validate_query(query)

        validate_positive_integer(
            top_k,
            "top_k",
            MAX_TOP_K,
        )

        require(
            top_k <= (
                self.semantic_depth
                + self.keyword_depth
            ),
            "top_k exceeds combined candidate depth.",
        )

        document_type = self.validate_filter(
            document_type,
            "document_type",
        )

        document_id = self.validate_filter(
            document_id,
            "document_id",
        )

        filters = {
            "document_type": document_type,
            "document_id": document_id,
        }

        semantic_started = time.perf_counter()

        try:
            semantic_response = (
                self.semantic_engine.search(
                    query,
                    top_k=self.semantic_depth,
                    **filters,
                )
            )

        except ValueError:
            raise

        except Exception as error:
            raise HybridRetrievalError(
                "Semantic retrieval failed."
            ) from error

        semantic_ms = (
            time.perf_counter()
            - semantic_started
        ) * 1000

        keyword_started = time.perf_counter()

        try:
            keyword_response = (
                self.keyword_engine.search(
                    query,
                    top_k=self.keyword_depth,
                    **filters,
                )
            )

        except ValueError:
            raise

        except Exception as error:
            raise HybridRetrievalError(
                "BM25 retrieval failed."
            ) from error

        keyword_ms = (
            time.perf_counter()
            - keyword_started
        ) * 1000

        fusion_started = time.perf_counter()

        semantic_results = semantic_response[
            "results"
        ]

        keyword_results = keyword_response[
            "results"
        ]

        fused = fuse_rankings(
            semantic_results,
            keyword_results,
            rrf_k=self.rrf_k,
            semantic_weight=self.semantic_weight,
            keyword_weight=self.keyword_weight,
        )

        semantic_ids = {
            result["chunk_id"]
            for result in semantic_results
        }

        keyword_ids = {
            result["chunk_id"]
            for result in keyword_results
        }

        shared_ids = semantic_ids & keyword_ids
        union_ids = semantic_ids | keyword_ids

        require(
            len(fused) == len(union_ids),
            "Fused candidate coverage mismatch.",
        )

        selected = fused[:top_k]

        for result in selected:
            if document_type is not None:
                require(
                    document_type
                    in result["document_types"],
                    "Document-type filter violation.",
                )

            if document_id is not None:
                require(
                    result["document_id"]
                    == document_id,
                    "Document ID filter violation.",
                )

        unique_documents = len({
            result["document_id"]
            for result in selected
        })

        fusion_ms = (
            time.perf_counter()
            - fusion_started
        ) * 1000

        total_ms = (
            time.perf_counter() - started
        ) * 1000

        return {
            "query": query,
            "retrieval_strategy": "hybrid_rrf",
            "score_type": "weighted_reciprocal_rank",
            "top_k": top_k,
            "result_count": len(selected),
            "unique_document_count": unique_documents,
            "parameters": {
                "rrf_k": self.rrf_k,
                "semantic_depth": self.semantic_depth,
                "keyword_depth": self.keyword_depth,
                "semantic_weight": self.semantic_weight,
                "keyword_weight": self.keyword_weight,
            },
            "filters": filters,
            "candidate_statistics": {
                "semantic_candidates": len(
                    semantic_ids
                ),
                "bm25_candidates": len(
                    keyword_ids
                ),
                "shared_candidates": len(
                    shared_ids
                ),
                "semantic_only_candidates": len(
                    semantic_ids - keyword_ids
                ),
                "bm25_only_candidates": len(
                    keyword_ids - semantic_ids
                ),
                "unique_candidates": len(
                    union_ids
                ),
                "duplicates_removed": len(
                    shared_ids
                ),
                "candidate_jaccard_similarity": (
                    len(shared_ids) / len(union_ids)
                    if union_ids
                    else 0.0
                ),
            },
            "latency_ms": {
                "semantic_retrieval": semantic_ms,
                "bm25_retrieval": keyword_ms,
                "fusion": fusion_ms,
                "total": total_ms,
            },
            "component_latency_ms": {
                "semantic": semantic_response[
                    "latency_ms"
                ],
                "bm25": keyword_response[
                    "latency_ms"
                ],
            },
            "results": selected,
        }

    def close(self):
        if not self.closed:
            try:
                self._resources.close()
            finally:
                self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError(
                "Hybrid search engine is closed."
            )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()


def display_results(response):
    print("\n" + "=" * 70)
    print("HYBRID RETRIEVAL RESULTS")
    print("=" * 70)

    print(f"Query: {response['query']}")
    print(
        f"Results: {response['result_count']}"
    )

    print(
        "Unique documents: "
        f"{response['unique_document_count']}"
    )

    print("\nCandidate statistics:")

    for name, value in response[
        "candidate_statistics"
    ].items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value:,}")

    for result in response["results"]:
        print("\n" + "-" * 70)

        print(
            f"Rank {result['rank']} | "
            f"RRF score: {result['score']:.8f}"
        )

        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Chunk ID: {result['chunk_id']}")

        print(
            "Retrieved by: "
            + ", ".join(result["retrieved_by"])
        )

        print(
            f"Semantic rank: "
            f"{result['semantic_rank']}"
        )

        print(
            f"Semantic score: "
            f"{result['semantic_score']}"
        )

        print(
            f"BM25 rank: "
            f"{result['bm25_rank']}"
        )

        print(
            f"BM25 score: "
            f"{result['bm25_score']}"
        )

        print(
            "Matched terms: "
            + ", ".join(result["matched_terms"])
        )

        print("\n" + result["text"])

    print("\nLatency:")

    for name, value in response[
        "latency_ms"
    ].items():
        print(f"  {name}: {value:.2f} ms")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Enterprise hybrid retrieval using "
            "weighted Reciprocal Rank Fusion."
        )
    )

    parser.add_argument("--query")

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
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
        "--semantic-weight",
        type=float,
        default=DEFAULT_SEMANTIC_WEIGHT,
    )

    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=DEFAULT_KEYWORD_WEIGHT,
    )

    parser.add_argument("--document-type")
    parser.add_argument("--document-id")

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
        with HybridSearchEngine(
            rrf_k=args.rrf_k,
            semantic_depth=args.semantic_depth,
            keyword_depth=args.keyword_depth,
            semantic_weight=args.semantic_weight,
            keyword_weight=args.keyword_weight,
        ) as engine:

            search_options = {
                "top_k": args.top_k,
                "document_type": args.document_type,
                "document_id": args.document_id,
            }

            if args.query is not None:
                response = engine.search(
                    args.query,
                    **search_options,
                )

                if args.json:
                    print(json.dumps(
                        response,
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    ))
                else:
                    display_results(response)

                return

            print(
                "Hybrid engine initialised in "
                f"{engine.initialisation_ms:.2f} ms."
            )

            print(
                "Enter a query or type exit to quit."
            )

            while True:
                try:
                    query = input(
                        "\nHybrid query: "
                    ).strip()

                except (EOFError, KeyboardInterrupt):
                    print("\nExiting.")
                    break

                if query.lower() in (
                    "exit",
                    "quit",
                ):
                    break

                try:
                    response = engine.search(
                        query,
                        **search_options,
                    )

                    display_results(response)

                except (
                    ValueError,
                    HybridRetrievalError,
                ) as error:
                    print(f"Search error: {error}")

    except (
        ValueError,
        HybridRetrievalError,
    ) as error:
        parser.exit(
            status=1,
            message=f"Error: {error}\n",
        )


if __name__ == "__main__":
    main()
