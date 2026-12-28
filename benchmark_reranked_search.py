
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

from reranker import RerankedSearchEngine
from keyword_search import INDEX_PATH, SOURCE_FILE


PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "evaluation"
    / "reranked_search_benchmark.json"
)

RANDOM_SEED = 42
TOP_K = 5

STRATEGIES = (
    "semantic",
    "bm25",
    "hybrid",
    "reranked",
)

QUERIES = [
    "What is the incident escalation procedure?",
    "How are model inference service outages handled?",
    "What are the requirements for model deployment?",
    "model deployment requirements",
    "rollback",
    "SLO",
    "How should customer-managed encryption keys be rotated?",
    "What evidence is required for security audits?",
    "How is inference capacity forecast and allocated?",
    "zznonexistentkeywordxyz123",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def percentile(values, percentage):
    require(
        bool(values),
        "Cannot calculate an empty percentile.",
    )

    ordered = sorted(values)

    position = (
        (len(ordered) - 1)
        * percentage
        / 100
    )

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (ordered[upper] - ordered[lower])
    )


def summarise(values):
    require(
        bool(values),
        "No measurements available.",
    )

    require(
        all(
            math.isfinite(value) and value >= 0
            for value in values
        ),
        "Invalid latency measurement.",
    )

    mean = statistics.mean(values)

    return {
        "sample_count": len(values),
        "mean_ms": mean,
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "standard_deviation_ms": (
            statistics.pstdev(values)
        ),
        "sequential_queries_per_second": (
            1000 / mean if mean > 0 else None
        ),
    }


def jaccard(first, second):
    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return None

    return len(first & second) / len(union)


def execute_search(engine, strategy, query):
    start = time.perf_counter()

    if strategy == "semantic":
        response = (
            engine.hybrid_engine.semantic_engine
            .search(query, top_k=TOP_K)
        )

    elif strategy == "bm25":
        response = (
            engine.hybrid_engine.keyword_engine
            .search(query, top_k=TOP_K)
        )

    elif strategy == "hybrid":
        response = engine.hybrid_engine.search(
            query,
            top_k=TOP_K,
        )

    elif strategy == "reranked":
        response = engine.search(
            query,
            top_k=TOP_K,
        )

    else:
        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    results = response["results"]

    require(
        response["result_count"] == len(results),
        "Result count mismatch.",
    )

    require(
        len(results) <= TOP_K,
        "Too many results returned.",
    )

    chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    require(
        len(chunk_ids) == len(set(chunk_ids)),
        "Duplicate result chunks detected.",
    )

    require(
        [
            result["rank"]
            for result in results
        ]
        == list(range(1, len(results) + 1)),
        "Invalid result ranking.",
    )

    scores = [
        result["score"]
        for result in results
    ]

    require(
        all(math.isfinite(score) for score in scores),
        "Nonfinite result score.",
    )

    require(
        scores == sorted(scores, reverse=True),
        "Results are not ordered by score.",
    )

    require(
        math.isfinite(elapsed_ms)
        and elapsed_ms >= 0,
        "Invalid measured latency.",
    )

    measurement = {
        "strategy": strategy,
        "query": query,
        "elapsed_ms": elapsed_ms,
        "reported_latency_ms": (
            response["latency_ms"]
        ),
        "result_count": len(results),
        "chunk_ids": chunk_ids,
        "document_ids": [
            result["document_id"]
            for result in results
        ],
        "results": [
            {
                "rank": result["rank"],
                "chunk_id": result["chunk_id"],
                "document_id": result["document_id"],
                "title": result["title"],
                "score": result["score"],
                "rrf_rank": result.get("rrf_rank"),
                "rrf_score": result.get("rrf_score"),
                "rank_change": result.get(
                    "rank_change"
                ),
            }
            for result in results
        ],
    }

    if strategy == "reranked":
        measurement["candidate_statistics"] = (
            response["candidate_statistics"]
        )

        measurement["token_statistics"] = (
            response["token_statistics"]
        )

    return measurement


def run_warmup(engine, warmup):
    print("\nWARM-UP PHASE")
    print("-" * 75)

    for index in range(warmup):
        query = QUERIES[index % len(QUERIES)]

        for strategy in STRATEGIES:
            execute_search(
                engine,
                strategy,
                query,
            )

        print(
            f"Warm-up round "
            f"{index + 1}/{warmup}: completed"
        )


def run_measurements(engine, repetitions):
    rng = random.Random(RANDOM_SEED)

    measurements = []

    print("\nMEASURED BENCHMARK")
    print("-" * 75)

    start = time.perf_counter()

    for repetition in range(1, repetitions + 1):
        queries = list(QUERIES)

        rng.shuffle(queries)

        for query in queries:
            strategies = list(STRATEGIES)

            rng.shuffle(strategies)

            for strategy in strategies:
                measurement = execute_search(
                    engine,
                    strategy,
                    query,
                )

                measurement["repetition"] = (
                    repetition
                )

                measurements.append(measurement)

        print(
            f"Repetition "
            f"{repetition}/{repetitions}: "
            f"{len(measurements)} searches completed"
        )

    duration = time.perf_counter() - start

    return measurements, duration


def summarise_strategies(measurements):
    summary = {}

    for strategy in STRATEGIES:
        selected = [
            item
            for item in measurements
            if item["strategy"] == strategy
        ]

        latency = summarise([
            item["elapsed_ms"]
            for item in selected
        ])

        query_summary = {}
        stable_queries = 0

        for query in QUERIES:
            runs = [
                item
                for item in selected
                if item["query"] == query
            ]

            rankings = {
                tuple(item["chunk_ids"])
                for item in runs
            }

            stable = len(rankings) == 1

            stable_queries += int(stable)

            query_summary[query] = {
                "latency": summarise([
                    item["elapsed_ms"]
                    for item in runs
                ]),
                "ranking_stable": stable,
                "mean_result_count": (
                    statistics.mean([
                        item["result_count"]
                        for item in runs
                    ])
                ),
            }

        summary[strategy] = {
            "latency": latency,
            "stable_queries": stable_queries,
            "total_queries": len(QUERIES),
            "per_query": query_summary,
        }

    return summary


def compare_rankings(measurements):
    grouped = {}

    for item in measurements:
        key = (
            item["repetition"],
            item["query"],
        )

        grouped.setdefault(key, {})[
            item["strategy"]
        ] = item

    comparisons = []

    for (repetition, query), group in grouped.items():
        require(
            set(group) == set(STRATEGIES),
            "Incomplete strategy comparison.",
        )

        hybrid = group["hybrid"]
        reranked = group["reranked"]

        comparisons.append({
            "repetition": repetition,
            "query": query,
            "chunk_jaccard": jaccard(
                hybrid["chunk_ids"],
                reranked["chunk_ids"],
            ),
            "document_jaccard": jaccard(
                hybrid["document_ids"],
                reranked["document_ids"],
            ),
            "top_result_changed": (
                hybrid["chunk_ids"][:1]
                != reranked["chunk_ids"][:1]
            ),
            "new_top_five_chunks": len(
                set(reranked["chunk_ids"])
                - set(hybrid["chunk_ids"])
            ),
            "additional_latency_ms": (
                reranked["elapsed_ms"]
                - hybrid["elapsed_ms"]
            ),
        })

    return comparisons


def summarise_components(measurements):
    selected = [
        item
        for item in measurements
        if item["strategy"] == "reranked"
    ]

    components = (
        "hybrid_retrieval",
        "reranking",
        "tokenisation",
        "inference",
        "ranking",
        "total",
    )

    return {
        component: summarise([
            item["reported_latency_ms"][component]
            for item in selected
        ])
        for component in components
    }


def write_report(report):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = OUTPUT_FILE.with_suffix(
        ".json.tmp"
    )

    created = False

    try:
        with temporary.open(
            "x",
            encoding="utf-8",
        ) as file:
            created = True

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

        temporary.replace(OUTPUT_FILE)

    except BaseException:
        if created:
            temporary.unlink(missing_ok=True)

        raise


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Integrated retrieval and "
            "cross-encoder performance benchmark."
        )
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if not 1 <= args.repetitions <= 100:
        parser.error(
            "Repetitions must be between 1 and 100."
        )

    if not 0 <= args.warmup <= 100:
        parser.error(
            "Warm-up must be between 0 and 100."
        )

    print("=" * 75)
    print("INTEGRATED RERANKED SEARCH BENCHMARK")
    print("=" * 75)

    print(f"Queries: {len(QUERIES)}")
    print(f"Strategies: {len(STRATEGIES)}")
    print(f"Repetitions: {args.repetitions}")
    print(f"Random seed: {RANDOM_SEED}")

    source_before = sha256_file(SOURCE_FILE)
    index_before = sha256_file(INDEX_PATH)

    with RerankedSearchEngine(
        candidate_depth=20,
        batch_size=1,
        semantic_depth=20,
        keyword_depth=20,
    ) as engine:

        initialisation_ms = (
            engine.initialisation_ms
        )

        print(
            f"Engine initialisation: "
            f"{initialisation_ms:.2f} ms"
        )

        run_warmup(engine, args.warmup)

        measurements, duration = run_measurements(
            engine,
            args.repetitions,
        )

    expected_count = (
        len(QUERIES)
        * len(STRATEGIES)
        * args.repetitions
    )

    require(
        len(measurements) == expected_count,
        "Measured search count mismatch.",
    )

    source_after = sha256_file(SOURCE_FILE)
    index_after = sha256_file(INDEX_PATH)

    require(
        source_before == source_after,
        "Source fingerprint changed.",
    )

    require(
        index_before == index_after,
        "BM25 index fingerprint changed.",
    )

    summary = summarise_strategies(
        measurements
    )

    comparisons = compare_rankings(
        measurements
    )

    components = summarise_components(
        measurements
    )

    chunk_overlaps = [
        item["chunk_jaccard"]
        for item in comparisons
        if item["chunk_jaccard"] is not None
    ]

    document_overlaps = [
        item["document_jaccard"]
        for item in comparisons
        if item["document_jaccard"] is not None
    ]

    comparison_summary = {
        "comparison_count": len(comparisons),
        "mean_chunk_jaccard": (
            statistics.mean(chunk_overlaps)
            if chunk_overlaps else None
        ),
        "mean_document_jaccard": (
            statistics.mean(document_overlaps)
            if document_overlaps else None
        ),
        "top_result_change_rate": (
            statistics.mean([
                item["top_result_changed"]
                for item in comparisons
            ])
        ),
        "mean_new_top_five_chunks": (
            statistics.mean([
                item["new_top_five_chunks"]
                for item in comparisons
            ])
        ),
        "mean_additional_latency_ms": (
            statistics.mean([
                item["additional_latency_ms"]
                for item in comparisons
            ])
        ),
    }

    report = {
        "schema_version": 1,
        "benchmark_type": (
            "integrated_reranked_search"
        ),
        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "configuration": {
            "random_seed": RANDOM_SEED,
            "queries": QUERIES,
            "strategies": STRATEGIES,
            "repetitions": args.repetitions,
            "warmup_rounds": args.warmup,
            "top_k": TOP_K,
            "candidate_depth": 20,
            "batch_size": 1,
            "semantic_depth": 20,
            "keyword_depth": 20,
            "score_threshold": None,
        },
        "initialisation_ms": initialisation_ms,
        "source_sha256": source_before,
        "bm25_index_sha256": index_before,
        "measured_searches": len(measurements),
        "measurement_seconds": duration,
        "strategy_summary": summary,
        "reranking_components": components,
        "comparison_summary": comparison_summary,
        "comparisons": comparisons,
        "measurements": measurements,
        "limitations": [
            "Exploratory queries without relevance labels.",
            "Sequential single-user CPU measurements.",
            "Model initialisation excluded from search latency.",
            "Warm-up searches excluded.",
            "Ranking changes do not establish accuracy gains.",
            "P99 is exploratory with limited sample sizes.",
            "Qdrant storage fingerprint not checked.",
        ],
    }

    write_report(report)

    print("\n" + "=" * 75)
    print("COMPARATIVE PERFORMANCE RESULTS")
    print("=" * 75)

    print(
        f"{'Strategy':<12}"
        f"{'Mean ms':>11}"
        f"{'P50':>11}"
        f"{'P95':>11}"
        f"{'P99':>11}"
        f"{'QPS':>10}"
    )

    for strategy in STRATEGIES:
        latency = summary[strategy]["latency"]

        print(
            f"{strategy:<12}"
            f"{latency['mean_ms']:>11.2f}"
            f"{latency['p50_ms']:>11.2f}"
            f"{latency['p95_ms']:>11.2f}"
            f"{latency['p99_ms']:>11.2f}"
            f"{latency['sequential_queries_per_second']:>10.2f}"
        )

    print("\nRANKING STABILITY")
    print("-" * 75)

    for strategy in STRATEGIES:
        print(
            f"{strategy}: "
            f"{summary[strategy]['stable_queries']}"
            f"/{len(QUERIES)} stable queries"
        )

    print("\nRERANKING COMPONENT LATENCY")
    print("-" * 75)

    for component, values in components.items():
        print(
            f"{component:<22}"
            f"Mean: {values['mean_ms']:>9.2f} ms | "
            f"P95: {values['p95_ms']:>9.2f} ms"
        )

    print("\nHYBRID VS RERANKED COMPARISON")
    print("-" * 75)

    for key, value in comparison_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "=" * 75)
    print("FINAL VALIDATION")
    print("=" * 75)

    print(f"Measured searches: {len(measurements)}")
    print(f"Measurement duration: {duration:.2f}s")
    print("Source fingerprint: PASSED")
    print("BM25 index fingerprint: PASSED")
    print("Result validation: PASSED")
    print(f"Report: {OUTPUT_FILE}")
    print(f"Report SHA256: {sha256_file(OUTPUT_FILE)}")
    print("Benchmark execution: COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
