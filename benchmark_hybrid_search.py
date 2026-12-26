
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

from hybrid_search import HybridSearchEngine
from keyword_search import INDEX_PATH, SOURCE_FILE


PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "evaluation"
    / "hybrid_benchmark.json"
)

DEFAULT_REPETITIONS = 10
DEFAULT_WARMUP = 5
TOP_K = 5
RANDOM_SEED = 42

ENGINE_NAMES = (
    "semantic",
    "bm25",
    "hybrid",
)

QUERIES = (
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
)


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


def percentile(values, probability):
    require(
        bool(values),
        "Cannot calculate percentile of empty data.",
    )

    require(
        0 <= probability <= 1,
        "Invalid percentile probability.",
    )

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * probability

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (
            ordered[upper]
            - ordered[lower]
        )
    )


def summarise_latencies(values):
    require(
        bool(values),
        "No latency measurements.",
    )

    require(
        all(
            math.isfinite(value)
            and value >= 0
            for value in values
        ),
        "Invalid latency measurement.",
    )

    total = math.fsum(values)

    require(
        total > 0,
        "Total measured latency must be positive.",
    )

    return {
        "sample_count": len(values),
        "mean_ms": statistics.mean(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "standard_deviation_ms": (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        ),
        "total_search_seconds": total / 1000,
        "sequential_queries_per_second": (
            len(values) / (total / 1000)
        ),
    }


def jaccard_similarity(first, second):
    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return None

    return len(first & second) / len(union)


def validate_response(
    response,
    query,
    engine_name,
):
    require(
        response["query"] == query,
        f"Query mismatch: {engine_name}",
    )

    results = response["results"]

    require(
        response["result_count"] == len(results),
        f"Result count mismatch: {engine_name}",
    )

    require(
        len(results) <= TOP_K,
        f"Too many results: {engine_name}",
    )

    chunk_ids = set()

    previous_score = float("inf")

    for expected_rank, result in enumerate(
        results,
        start=1,
    ):
        require(
            result["rank"] == expected_rank,
            f"Invalid rank sequence: {engine_name}",
        )

        chunk_id = result["chunk_id"]

        require(
            chunk_id not in chunk_ids,
            f"Duplicate chunk: {engine_name}",
        )

        chunk_ids.add(chunk_id)

        score = result["score"]

        require(
            math.isfinite(score),
            f"Nonfinite score: {engine_name}",
        )

        require(
            score <= previous_score,
            f"Incorrect score order: {engine_name}",
        )

        previous_score = score

    return results


def compact_results(results):
    fields = (
        "rank",
        "chunk_id",
        "document_id",
        "title",
        "score",
        "semantic_rank",
        "semantic_score",
        "bm25_rank",
        "bm25_score",
        "retrieved_by",
    )

    return [
        {
            field: result[field]
            for field in fields
            if field in result
        }
        for result in results
    ]


def execute_search(
    engine,
    engine_name,
    query,
):
    if engine_name == "semantic":
        search_function = (
            engine.semantic_engine.search
        )

    elif engine_name == "bm25":
        search_function = (
            engine.keyword_engine.search
        )

    elif engine_name == "hybrid":
        search_function = engine.search

    else:
        raise ValueError(
            f"Unknown engine: {engine_name}"
        )

    started = time.perf_counter()

    response = search_function(
        query,
        top_k=TOP_K,
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    results = validate_response(
        response,
        query,
        engine_name,
    )

    return {
        "engine": engine_name,
        "query": query,
        "wall_clock_latency_ms": elapsed_ms,
        "internal_latency_ms": response[
            "latency_ms"
        ],
        "result_count": len(results),
        "unique_document_count": len({
            result["document_id"]
            for result in results
        }),
        "results": compact_results(results),
        "candidate_statistics": response.get(
            "candidate_statistics"
        ),
    }


def run_warmup(engine, warmup_count):
    print("\nWARM-UP PHASE")
    print("-" * 60)

    rng = random.Random(RANDOM_SEED)

    for index in range(warmup_count):
        query = QUERIES[index % len(QUERIES)]

        engine_order = list(ENGINE_NAMES)

        rng.shuffle(engine_order)

        for engine_name in engine_order:
            execute_search(
                engine,
                engine_name,
                query,
            )

        print(
            f"Warm-up round "
            f"{index + 1}/{warmup_count}"
        )

    print("Warm-up completed.")


def run_measurements(engine, repetitions):
    print("\nMEASURED SEARCH PHASE")
    print("-" * 60)

    rng = random.Random(RANDOM_SEED)

    measurements = []

    expected_count = (
        len(QUERIES)
        * repetitions
        * len(ENGINE_NAMES)
    )

    started = time.perf_counter()

    for repetition in range(
        1,
        repetitions + 1,
    ):
        query_order = list(
            enumerate(QUERIES, start=1)
        )

        rng.shuffle(query_order)

        for query_id, query in query_order:
            engine_order = list(ENGINE_NAMES)

            rng.shuffle(engine_order)

            for engine_name in engine_order:
                record = execute_search(
                    engine,
                    engine_name,
                    query,
                )

                record["query_id"] = query_id

                record["repetition"] = repetition

                record["execution_index"] = (
                    len(measurements) + 1
                )

                measurements.append(record)

        print(
            f"Repetition "
            f"{repetition}/{repetitions} | "
            f"{len(measurements)}/"
            f"{expected_count} searches"
        )

    duration = (
        time.perf_counter() - started
    )

    require(
        len(measurements) == expected_count,
        "Incomplete benchmark measurements.",
    )

    return measurements, duration


def summarise_engines(
    measurements,
    repetitions,
):
    summaries = {}

    for engine_name in ENGINE_NAMES:
        records = [
            record
            for record in measurements
            if record["engine"] == engine_name
        ]

        require(
            len(records)
            == len(QUERIES) * repetitions,
            f"Incorrect sample count: {engine_name}",
        )

        summary = summarise_latencies([
            record["wall_clock_latency_ms"]
            for record in records
        ])

        summary["mean_result_count"] = (
            statistics.mean([
                record["result_count"]
                for record in records
            ])
        )

        summary["mean_unique_documents"] = (
            statistics.mean([
                record["unique_document_count"]
                for record in records
            ])
        )

        summary["empty_result_searches"] = sum(
            record["result_count"] == 0
            for record in records
        )

        summary["per_query"] = {}

        stable_queries = 0

        for query_id, query in enumerate(
            QUERIES,
            start=1,
        ):
            query_records = [
                record
                for record in records
                if record["query_id"] == query_id
            ]

            require(
                len(query_records) == repetitions,
                "Incomplete per-query measurements.",
            )

            rankings = [
                tuple(
                    result["chunk_id"]
                    for result in record["results"]
                )
                for record in query_records
            ]

            stable = all(
                ranking == rankings[0]
                for ranking in rankings
            )

            stable_queries += int(stable)

            query_summary = summarise_latencies([
                record["wall_clock_latency_ms"]
                for record in query_records
            ])

            query_summary["query"] = query

            query_summary[
                "ranking_stable_across_repetitions"
            ] = stable

            summary["per_query"][
                str(query_id)
            ] = query_summary

        summary["stable_query_count"] = (
            stable_queries
        )

        summary["ranking_stability_rate"] = (
            stable_queries / len(QUERIES)
        )

        summaries[engine_name] = summary

    return summaries


def compare_rankings(
    measurements,
    repetitions,
):
    lookup = {
        (
            record["repetition"],
            record["query_id"],
            record["engine"],
        ): record
        for record in measurements
    }

    comparisons = []

    for repetition in range(
        1,
        repetitions + 1,
    ):
        for query_id, query in enumerate(
            QUERIES,
            start=1,
        ):
            records = {
                engine_name: lookup[
                    (
                        repetition,
                        query_id,
                        engine_name,
                    )
                ]
                for engine_name in ENGINE_NAMES
            }

            chunk_sets = {
                name: {
                    result["chunk_id"]
                    for result in record["results"]
                }
                for name, record in records.items()
            }

            document_sets = {
                name: {
                    result["document_id"]
                    for result in record["results"]
                }
                for name, record in records.items()
            }

            comparisons.append({
                "repetition": repetition,
                "query_id": query_id,
                "query": query,
                "semantic_bm25_chunk_jaccard": (
                    jaccard_similarity(
                        chunk_sets["semantic"],
                        chunk_sets["bm25"],
                    )
                ),
                "semantic_hybrid_chunk_jaccard": (
                    jaccard_similarity(
                        chunk_sets["semantic"],
                        chunk_sets["hybrid"],
                    )
                ),
                "bm25_hybrid_chunk_jaccard": (
                    jaccard_similarity(
                        chunk_sets["bm25"],
                        chunk_sets["hybrid"],
                    )
                ),
                "semantic_bm25_document_jaccard": (
                    jaccard_similarity(
                        document_sets["semantic"],
                        document_sets["bm25"],
                    )
                ),
                "semantic_hybrid_document_jaccard": (
                    jaccard_similarity(
                        document_sets["semantic"],
                        document_sets["hybrid"],
                    )
                ),
                "bm25_hybrid_document_jaccard": (
                    jaccard_similarity(
                        document_sets["bm25"],
                        document_sets["hybrid"],
                    )
                ),
                "hybrid_candidate_statistics": (
                    records["hybrid"][
                        "candidate_statistics"
                    ]
                ),
                "top_ranked_documents": {
                    name: (
                        record["results"][0]["title"]
                        if record["results"]
                        else None
                    )
                    for name, record in records.items()
                },
            })

    metrics = (
        "semantic_bm25_chunk_jaccard",
        "semantic_hybrid_chunk_jaccard",
        "bm25_hybrid_chunk_jaccard",
        "semantic_bm25_document_jaccard",
        "semantic_hybrid_document_jaccard",
        "bm25_hybrid_document_jaccard",
    )

    overlap_summary = {}

    for metric in metrics:
        values = [
            comparison[metric]
            for comparison in comparisons
            if comparison[metric] is not None
        ]

        overlap_summary[metric] = {
            "mean": (
                statistics.mean(values)
                if values
                else None
            ),
            "defined_samples": len(values),
            "undefined_samples": (
                len(comparisons) - len(values)
            ),
        }

    candidate_statistics = [
        record["hybrid_candidate_statistics"]
        for record in comparisons
    ]

    candidate_summary = {}

    for field in (
        "semantic_candidates",
        "bm25_candidates",
        "shared_candidates",
        "unique_candidates",
        "duplicates_removed",
        "candidate_jaccard_similarity",
    ):
        candidate_summary[
            f"mean_{field}"
        ] = statistics.mean([
            item[field]
            for item in candidate_statistics
        ])

    return {
        "comparison_count": len(comparisons),
        "top_k_overlap_summary": overlap_summary,
        "hybrid_candidate_summary": (
            candidate_summary
        ),
        "comparisons": comparisons,
    }


def summarise_hybrid_components(measurements):
    records = [
        record
        for record in measurements
        if record["engine"] == "hybrid"
    ]

    return {
        component: summarise_latencies([
            record["internal_latency_ms"][
                component
            ]
            for record in records
        ])
        for component in (
            "semantic_retrieval",
            "bm25_retrieval",
            "fusion",
            "total",
        )
    }


def write_report(report):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = OUTPUT_FILE.with_suffix(
        ".json.tmp"
    )

    require(
        not temporary_file.exists(),
        (
            "Temporary benchmark file already exists. "
            "Inspect it before continuing."
        ),
    )

    created = False

    try:
        with temporary_file.open(
            "x",
            encoding="utf-8",
        ) as file:
            created = True

            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

            file.write("\n")

        temporary_file.replace(OUTPUT_FILE)

    except BaseException:
        if created:
            temporary_file.unlink(
                missing_ok=True
            )

        raise


def display_summary(report):
    print("\n" + "=" * 90)
    print("COMPARATIVE RETRIEVAL BENCHMARK")
    print("=" * 90)

    print(
        f"{'Engine':<12}"
        f"{'Mean':>11}"
        f"{'P50':>11}"
        f"{'P95':>11}"
        f"{'P99':>11}"
        f"{'QPS':>11}"
    )

    print("-" * 90)

    for engine_name in ENGINE_NAMES:
        summary = report[
            "engine_summaries"
        ][engine_name]

        print(
            f"{engine_name:<12}"
            f"{summary['mean_ms']:>11.2f}"
            f"{summary['p50_ms']:>11.2f}"
            f"{summary['p95_ms']:>11.2f}"
            f"{summary['p99_ms']:>11.2f}"
            f"{summary['sequential_queries_per_second']:>11.2f}"
        )

    print("\nAll latency measurements are in ms.")

    print("\nRANKING STABILITY")
    print("-" * 60)

    for engine_name in ENGINE_NAMES:
        summary = report[
            "engine_summaries"
        ][engine_name]

        print(
            f"{engine_name}: "
            f"{summary['stable_query_count']}/"
            f"{len(QUERIES)} stable queries "
            f"({summary['ranking_stability_rate']:.2%})"
        )

    print("\nHYBRID COMPONENT LATENCY")
    print("-" * 60)

    for component, summary in report[
        "hybrid_component_summaries"
    ].items():
        print(
            f"{component}: "
            f"mean={summary['mean_ms']:.3f} ms | "
            f"P95={summary['p95_ms']:.3f} ms"
        )

    print("\nHYBRID CANDIDATE STATISTICS")
    print("-" * 60)

    for field, value in report[
        "ranking_comparisons"
    ]["hybrid_candidate_summary"].items():
        print(f"{field}: {value:.4f}")

    print("\nTOP-K RANKING OVERLAP")
    print("-" * 60)

    for field, summary in report[
        "ranking_comparisons"
    ]["top_k_overlap_summary"].items():
        value = summary["mean"]

        formatted = (
            f"{value:.2%}"
            if value is not None
            else "undefined"
        )

        print(f"{field}: {formatted}")

    print("\nPER-QUERY TOP-RANKED DOCUMENTS")
    print("-" * 60)

    for comparison in report[
        "ranking_comparisons"
    ]["comparisons"]:
        if comparison["repetition"] != 1:
            continue

        print(
            f"\nQuery {comparison['query_id']}: "
            f"{comparison['query']}"
        )

        for engine_name, title in comparison[
            "top_ranked_documents"
        ].items():
            print(
                f"  {engine_name}: "
                f"{title or 'No results'}"
            )

    print("\nFINAL VALIDATION")
    print("-" * 60)

    print(
        "Measured searches: "
        f"{report['measured_search_count']}"
    )

    print(
        "Measurement duration: "
        f"{report['measurement_duration_seconds']:.2f}s"
    )

    print(
        "Source fingerprint unchanged: PASSED"
    )

    print(
        "BM25 fingerprint unchanged: PASSED"
    )

    print(f"Report: {OUTPUT_FILE}")

    print(
        f"Report SHA256: "
        f"{sha256_file(OUTPUT_FILE)}"
    )

    print("Benchmark validation: PASSED")

    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark semantic, BM25 and hybrid "
            "enterprise retrieval."
        )
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_REPETITIONS,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
    )

    args = parser.parse_args()

    require(
        1 <= args.repetitions <= 100,
        "Repetitions must be between 1 and 100.",
    )

    require(
        0 <= args.warmup <= 100,
        "Warm-up must be between 0 and 100.",
    )

    require(
        len(set(QUERIES)) == len(QUERIES),
        "Duplicate benchmark queries.",
    )

    source_hash_before = sha256_file(
        SOURCE_FILE
    )

    index_hash_before = sha256_file(
        INDEX_PATH
    )

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    print("=" * 70)
    print("ENTERPRISE RETRIEVAL BENCHMARK")
    print("=" * 70)

    print(f"Queries: {len(QUERIES)}")
    print(f"Repetitions: {args.repetitions}")
    print(f"Warm-up per engine: {args.warmup}")
    print(f"Top K: {TOP_K}")
    print(f"Random seed: {RANDOM_SEED}")

    with HybridSearchEngine() as engine:
        initialisation_ms = (
            engine.initialisation_ms
        )

        configuration = {
            "rrf_k": engine.rrf_k,
            "semantic_depth": (
                engine.semantic_depth
            ),
            "keyword_depth": (
                engine.keyword_depth
            ),
            "semantic_weight": (
                engine.semantic_weight
            ),
            "keyword_weight": (
                engine.keyword_weight
            ),
        }

        print(
            f"Engine initialisation: "
            f"{initialisation_ms:.2f} ms"
        )

        run_warmup(
            engine,
            args.warmup,
        )

        measurements, duration = (
            run_measurements(
                engine,
                args.repetitions,
            )
        )

    source_hash_after = sha256_file(
        SOURCE_FILE
    )

    index_hash_after = sha256_file(
        INDEX_PATH
    )

    require(
        source_hash_before == source_hash_after,
        "Source dataset changed during benchmark.",
    )

    require(
        index_hash_before == index_hash_after,
        "BM25 index changed during benchmark.",
    )

    report = {
        "benchmark_schema_version": 1,
        "benchmark_type": (
            "exploratory_retrieval_performance"
        ),
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": (
                platform.python_version()
            ),
            "python_executable": sys.executable,
        },
        "configuration": {
            "query_count": len(QUERIES),
            "queries": list(QUERIES),
            "repetitions": args.repetitions,
            "warmup_per_engine": args.warmup,
            "top_k": TOP_K,
            "random_seed": RANDOM_SEED,
            "execution": (
                "sequential_randomised_interleaved"
            ),
            "hybrid": configuration,
            "percentile_method": (
                "linear_interpolation"
            ),
        },
        "source_sha256": source_hash_before,
        "bm25_index_sha256": index_hash_before,
        "initialisation_ms": initialisation_ms,
        "measured_search_count": len(
            measurements
        ),
        "measurement_duration_seconds": duration,
        "engine_summaries": summarise_engines(
            measurements,
            args.repetitions,
        ),
        "hybrid_component_summaries": (
            summarise_hybrid_components(
                measurements
            )
        ),
        "ranking_comparisons": compare_rankings(
            measurements,
            args.repetitions,
        ),
        "measurements": measurements,
        "limitations": [
            "Exploratory queries without relevance labels.",
            "Not an accuracy or factuality evaluation.",
            "Sequential execution, not concurrent load testing.",
            "P99 is exploratory with small sample sizes.",
            "Hybrid uses deeper internal candidate retrieval.",
            "Repeated queries may benefit from caching.",
            "Warm-up and model initialisation excluded.",
            "Source and BM25 hashes checked; Qdrant files not hashed.",
            "Existing benchmark report replaced after successful run.",
        ],
    }

    write_report(report)

    display_summary(report)


if __name__ == "__main__":
    main()
