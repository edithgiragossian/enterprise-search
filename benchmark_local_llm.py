
from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import time

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from local_llm import (
    LocalLLMEngine,
    GenerationConfig,
    MODEL_PATH,
    EXPECTED_SHA256,
    sha256_file,
    peak_process_memory_mib,
)


PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "evaluation"
    / "local_llm_benchmark.json"
)

RANDOM_SEED = 42
REPETITIONS = 10
WARMUP_ROUNDS = 1

CONTEXT_SIZE = 4096
CPU_THREADS = 8
BATCH_SIZE = 256
GPU_LAYERS = 0

SYSTEM_PROMPT = (
    "You are an enterprise technical assistant. "
    "Answer using only the supplied context. "
    "Do not invent information. "
    "If the context is insufficient, say so. "
    "Provide a concise and accurate answer."
)

CONTEXT_BLOCKS = [
    (
        "The inference platform uses staged deployments. "
        "All production releases require automated "
        "validation, security review and approval "
        "from the responsible engineering team."
    ),
    (
        "Service availability is monitored using "
        "request success rates, latency measurements "
        "and infrastructure health indicators. "
        "Operational incidents must be recorded "
        "in the central incident management system."
    ),
    (
        "Capacity planning includes historical "
        "traffic analysis, projected demand, "
        "resource utilisation and regional "
        "availability requirements."
    ),
    (
        "Security controls include access reviews, "
        "encryption, audit logging and periodic "
        "verification of service permissions."
    ),
    (
        "Deployment teams must maintain documented "
        "rollback procedures and validate recovery "
        "mechanisms before releasing changes "
        "to production environments."
    ),
    (
        "Operational documentation must identify "
        "service dependencies, ownership, escalation "
        "procedures and recovery responsibilities."
    ),
    (
        "Monitoring dashboards track request volume, "
        "error rates, resource saturation and "
        "service-level objectives across environments."
    ),
    (
        "Infrastructure changes require documented "
        "risk assessments, testing evidence and "
        "appropriate approval before implementation."
    ),
]

WORKLOADS = [
    {
        "name": "short_context",
        "target_prompt_tokens": 128,
    },
    {
        "name": "medium_context",
        "target_prompt_tokens": 512,
    },
    {
        "name": "long_context",
        "target_prompt_tokens": 1024,
    },
    {
        "name": "extended_context",
        "target_prompt_tokens": 2048,
    },
]

GENERATION_CONFIG = GenerationConfig(
    max_new_tokens=128,
    temperature=0.0,
    top_p=0.9,
    top_k=40,
    repeat_penalty=1.1,
    seed=RANDOM_SEED,
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def percentile(values, probability):

    require(
        bool(values),
        "Cannot calculate percentile of empty data.",
    )

    require(
        0 <= probability <= 1,
        "Percentile probability must be between 0 and 1.",
    )

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * probability

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(ordered[lower])

    fraction = position - lower

    return float(
        ordered[lower]
        + (
            ordered[upper] - ordered[lower]
        ) * fraction
    )


def summarise(values):

    require(
        bool(values),
        "Cannot summarise empty measurements.",
    )

    require(
        all(
            math.isfinite(value)
            for value in values
        ),
        "Nonfinite benchmark measurement detected.",
    )

    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "standard_deviation": (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        ),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def build_prompt(
    engine,
    target_prompt_tokens,
    case_number,
):

    expected_days = 30 + case_number

    evidence = (
        f"Policy record BENCH-{case_number:03d}: "
        "Employees must submit expense claims "
        f"within {expected_days} calendar days "
        "of the expense."
    )

    question = (
        "According to the expense claim policy, "
        "within how many calendar days must "
        "employees submit expense claims?"
    )

    blocks = []

    def assemble():

        midpoint = len(blocks) // 2

        sections = (
            blocks[:midpoint]
            + [evidence]
            + blocks[midpoint:]
        )

        context = "\n\n".join(sections)

        return (
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

    prompt = assemble()

    token_count = engine.count_prompt_tokens(
        prompt,
        SYSTEM_PROMPT,
    )

    require(
        token_count <= target_prompt_tokens,
        "Base prompt exceeds workload target.",
    )

    block_index = 0

    while True:

        block = CONTEXT_BLOCKS[
            block_index % len(CONTEXT_BLOCKS)
        ]

        blocks.append(block)

        candidate = assemble()

        candidate_tokens = (
            engine.count_prompt_tokens(
                candidate,
                SYSTEM_PROMPT,
            )
        )

        if candidate_tokens > target_prompt_tokens:
            blocks.pop()
            break

        prompt = candidate
        token_count = candidate_tokens

        block_index += 1

    budget = engine.context_budget(
        prompt,
        SYSTEM_PROMPT,
        GENERATION_CONFIG,
    )

    require(
        budget["fits_context"],
        "Benchmark prompt exceeds context capacity.",
    )

    require(
        budget["prompt_tokens"] == token_count,
        "Prompt token accounting mismatch.",
    )

    require(
        token_count <= target_prompt_tokens,
        "Prompt exceeds target token count.",
    )

    return {
        "prompt": prompt,
        "prompt_tokens": token_count,
        "target_prompt_tokens": target_prompt_tokens,
        "expected_days": expected_days,
        "case_number": case_number,
        "prompt_sha256": hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest(),
    }


def check_expected_answer(answer, expected_days):

    import re

    pattern = (
        rf"\b{expected_days}\s+"
        r"(?:calendar\s+)?days\b"
    )

    return bool(
        re.search(
            pattern,
            answer,
            flags=re.IGNORECASE,
        )
    )


def validate_response(
    result,
    workload,
    config,
):

    require(
        isinstance(result["answer"], str),
        "Invalid generated answer type.",
    )

    require(
        bool(result["answer"].strip()),
        "Empty generated answer.",
    )

    usage = result["usage"]

    require(
        usage["prompt_tokens"]
        == workload["prompt_tokens"],
        "Unexpected prompt token count.",
    )

    require(
        0 < usage["completion_tokens"]
        <= config.max_new_tokens,
        "Invalid completion token count.",
    )

    require(
        usage["total_tokens"]
        == (
            usage["prompt_tokens"]
            + usage["completion_tokens"]
        ),
        "Total token accounting mismatch.",
    )

    require(
        usage["total_tokens"] <= CONTEXT_SIZE,
        "Context capacity exceeded.",
    )

    require(
        result["finish_reason"] in (
            "stop",
            "length",
        ),
        "Unexpected finish reason.",
    )

    for name, value in result["latency_ms"].items():

        require(
            math.isfinite(value)
            and value >= 0,
            f"Invalid latency measurement: {name}",
        )

    require(
        result["latency_ms"]["generation"] > 0,
        "Generation latency must be positive.",
    )

    require(
        result["latency_ms"]["total"]
        >= result["latency_ms"]["generation"],
        "Inconsistent latency measurements.",
    )

    require(
        math.isfinite(
            result[
                "effective_completion_tokens_per_second"
            ]
        )
        and result[
            "effective_completion_tokens_per_second"
        ] > 0,
        "Invalid generation throughput.",
    )

    require(
        math.isfinite(
            result["peak_process_memory_mib"]
        )
        and result["peak_process_memory_mib"] > 0,
        "Invalid process memory measurement.",
    )


def execute_workload(
    engine,
    workload,
    repetition,
):

    started = time.perf_counter()

    result = engine.generate(
        prompt=workload["prompt"],
        system_prompt=SYSTEM_PROMPT,
        config=GENERATION_CONFIG,
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    validate_response(
        result,
        workload,
        GENERATION_CONFIG,
    )

    answer_match = check_expected_answer(
        result["answer"],
        workload["expected_days"],
    )

    return {
        "workload": workload["name"],
        "repetition": repetition,
        "case_number": workload["case_number"],
        "prompt_sha256": workload["prompt_sha256"],
        "target_prompt_tokens": (
            workload["target_prompt_tokens"]
        ),
        "prompt_tokens": (
            result["usage"]["prompt_tokens"]
        ),
        "completion_tokens": (
            result["usage"]["completion_tokens"]
        ),
        "total_tokens": (
            result["usage"]["total_tokens"]
        ),
        "context_utilisation": (
            result["usage"]["context_utilisation"]
        ),
        "answer": result["answer"],
        "expected_days": workload["expected_days"],
        "expected_answer_match": answer_match,
        "finish_reason": result["finish_reason"],
        "reached_generation_limit": (
            result["reached_generation_limit"]
        ),
        "tokenisation_ms": (
            result["latency_ms"]["tokenisation"]
        ),
        "generation_ms": (
            result["latency_ms"]["generation"]
        ),
        "engine_total_ms": (
            result["latency_ms"]["total"]
        ),
        "external_total_ms": elapsed_ms,
        "effective_tokens_per_second": (
            result[
                "effective_completion_tokens_per_second"
            ]
        ),
        "peak_process_memory_mib": (
            result["peak_process_memory_mib"]
        ),
    }


def summarise_workload(records):

    require(
        len(records) == REPETITIONS,
        "Unexpected workload repetition count.",
    )

    expected_matches = sum(
        record["expected_answer_match"]
        for record in records
    )

    unique_answers = len({
        record["answer"]
        for record in records
    })

    unique_prompt_hashes = len({
        record["prompt_sha256"]
        for record in records
    })

    require(
        unique_prompt_hashes == 1,
        "Workload prompt changed between repetitions.",
    )

    return {
        "measured_runs": len(records),
        "prompt_tokens": records[0]["prompt_tokens"],
        "target_prompt_tokens": (
            records[0]["target_prompt_tokens"]
        ),
        "latency_ms": summarise([
            record["external_total_ms"]
            for record in records
        ]),
        "engine_latency_ms": summarise([
            record["engine_total_ms"]
            for record in records
        ]),
        "generation_ms": summarise([
            record["generation_ms"]
            for record in records
        ]),
        "tokenisation_ms": summarise([
            record["tokenisation_ms"]
            for record in records
        ]),
        "completion_tokens": summarise([
            record["completion_tokens"]
            for record in records
        ]),
        "effective_tokens_per_second": summarise([
            record["effective_tokens_per_second"]
            for record in records
        ]),
        "peak_process_memory_mib": summarise([
            record["peak_process_memory_mib"]
            for record in records
        ]),
        "expected_answer_matches": expected_matches,
        "expected_answer_match_rate": (
            expected_matches / len(records)
        ),
        "unique_answers": unique_answers,
        "exact_answer_repeatability": (
            unique_answers == 1
        ),
        "natural_completions": sum(
            record["finish_reason"] == "stop"
            for record in records
        ),
        "generation_limit_reached": sum(
            record["reached_generation_limit"]
            for record in records
        ),
    }


def write_report(report):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = OUTPUT_FILE.with_suffix(
        ".json.tmp"
    )

    try:

        content = json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"

        temporary_file.write_text(
            content,
            encoding="utf-8",
        )

        temporary_file.replace(OUTPUT_FILE)

    finally:

        if temporary_file.exists():
            temporary_file.unlink()


def print_summary(summaries):

    print("\n" + "=" * 78)
    print("LOCAL LLM PERFORMANCE SUMMARY")
    print("=" * 78)

    for name, summary in summaries.items():

        latency = summary["latency_ms"]

        throughput = summary[
            "effective_tokens_per_second"
        ]

        memory = summary[
            "peak_process_memory_mib"
        ]

        print(f"\nWorkload: {name}")

        print(
            "Prompt tokens: "
            f"{summary['prompt_tokens']}"
        )

        print(
            "Mean latency: "
            f"{latency['mean']:.2f} ms"
        )

        print(
            f"P50 latency: {latency['p50']:.2f} ms"
        )

        print(
            f"P95 latency: {latency['p95']:.2f} ms"
        )

        print(
            f"P99 latency: {latency['p99']:.2f} ms"
        )

        print(
            "Mean effective tokens/sec: "
            f"{throughput['mean']:.2f}"
        )

        print(
            "Peak process memory: "
            f"{memory['maximum']:.2f} MiB"
        )

        print(
            "Expected answer matches: "
            f"{summary['expected_answer_matches']}"
            f"/{summary['measured_runs']}"
        )

        print(
            "Exact answer repeatability: "
            f"{summary['exact_answer_repeatability']}"
        )

        print(
            "Natural completions: "
            f"{summary['natural_completions']}"
            f"/{summary['measured_runs']}"
        )


def main():

    benchmark_started = time.perf_counter()

    print("=" * 78)
    print("ENTERPRISE SEARCH — LOCAL LLM BENCHMARK")
    print("=" * 78)

    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Python: {platform.python_version()}")
    print(f"Context size: {CONTEXT_SIZE}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"GPU layers: {GPU_LAYERS}")
    print(f"Workloads: {len(WORKLOADS)}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Warmup rounds: {WARMUP_ROUNDS}")

    initial_hash = sha256_file(MODEL_PATH)

    require(
        initial_hash == EXPECTED_SHA256,
        "Model checksum verification failed.",
    )

    print("\nModel checksum: PASSED")

    rng = random.Random(RANDOM_SEED)

    records = []
    warmup_records = []
    prepared_workloads = []

    initial_memory = peak_process_memory_mib()

    with LocalLLMEngine(
        context_size=CONTEXT_SIZE,
        cpu_threads=CPU_THREADS,
        batch_size=BATCH_SIZE,
        gpu_layers=GPU_LAYERS,
        verbose=False,
    ) as engine:

        model_info = engine.model_info()

        print(
            "\nEngine initialisation: "
            f"{model_info['initialisation_ms']:.2f} ms"
        )

        print(
            "Model loading: "
            f"{model_info['model_loading_ms']:.2f} ms"
        )

        print("\nPreparing benchmark workloads...")

        for index, definition in enumerate(
            WORKLOADS
        ):

            workload = build_prompt(
                engine,
                definition["target_prompt_tokens"],
                index,
            )

            workload["name"] = definition["name"]

            prepared_workloads.append(workload)

            print(
                f"  {workload['name']}: "
                f"{workload['prompt_tokens']} "
                "prompt tokens"
            )

        print("\nExecuting warmup runs...")

        for repetition in range(
            1,
            WARMUP_ROUNDS + 1,
        ):

            order = prepared_workloads.copy()
            rng.shuffle(order)

            for workload in order:

                record = execute_workload(
                    engine,
                    workload,
                    repetition,
                )

                warmup_records.append(record)

                print(
                    f"  Warmup {workload['name']}: "
                    f"{record['external_total_ms']:.2f} ms",
                    flush=True,
                )

        print("\nExecuting measured benchmark runs...")

        measurement_started = time.perf_counter()

        total_runs = (
            REPETITIONS * len(prepared_workloads)
        )

        completed = 0

        for repetition in range(
            1,
            REPETITIONS + 1,
        ):

            order = prepared_workloads.copy()
            rng.shuffle(order)

            for workload in order:

                record = execute_workload(
                    engine,
                    workload,
                    repetition,
                )

                records.append(record)

                completed += 1

                print(
                    f"[{completed}/{total_runs}] "
                    f"{workload['name']} | "
                    f"{record['prompt_tokens']} input tokens | "
                    f"{record['completion_tokens']} output tokens | "
                    f"{record['external_total_ms']:.2f} ms | "
                    f"{record['effective_tokens_per_second']:.2f} tok/s | "
                    "answer match: "
                    f"{record['expected_answer_match']}",
                    flush=True,
                )

        measurement_seconds = (
            time.perf_counter()
            - measurement_started
        )

        final_memory = peak_process_memory_mib()

    require(
        len(records)
        == REPETITIONS * len(WORKLOADS),
        "Benchmark measurement count mismatch.",
    )

    grouped = defaultdict(list)

    for record in records:

        grouped[record["workload"]].append(
            record
        )

    summaries = {}

    for definition in WORKLOADS:

        name = definition["name"]

        summaries[name] = summarise_workload(
            grouped[name]
        )

    final_hash = sha256_file(MODEL_PATH)

    require(
        final_hash == initial_hash,
        "Model file changed during benchmarking.",
    )

    total_seconds = (
        time.perf_counter()
        - benchmark_started
    )

    total_matches = sum(
        record["expected_answer_match"]
        for record in records
    )

    report = {
        "schema_version": 1,
        "benchmark_name": (
            "local_llm_context_performance"
        ),
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python_version": (
                platform.python_version()
            ),
            "processor": platform.processor(),
        },
        "model": model_info,
        "configuration": {
            "random_seed": RANDOM_SEED,
            "repetitions": REPETITIONS,
            "warmup_rounds": WARMUP_ROUNDS,
            "context_size": CONTEXT_SIZE,
            "cpu_threads": CPU_THREADS,
            "batch_size": BATCH_SIZE,
            "gpu_layers": GPU_LAYERS,
            "max_new_tokens": (
                GENERATION_CONFIG.max_new_tokens
            ),
            "temperature": (
                GENERATION_CONFIG.temperature
            ),
            "top_p": GENERATION_CONFIG.top_p,
            "top_k": GENERATION_CONFIG.top_k,
            "repeat_penalty": (
                GENERATION_CONFIG.repeat_penalty
            ),
        },
        "integrity": {
            "model_sha256_before": initial_hash,
            "model_sha256_after": final_hash,
            "model_unchanged": True,
        },
        "workloads": prepared_workloads,
        "warmup_measurements": warmup_records,
        "measurements": records,
        "summaries": summaries,
        "overall": {
            "measured_runs": len(records),
            "warmup_runs": len(warmup_records),
            "measurement_duration_seconds": (
                measurement_seconds
            ),
            "total_duration_seconds": (
                total_seconds
            ),
            "expected_answer_matches": (
                total_matches
            ),
            "expected_answer_match_rate": (
                total_matches / len(records)
            ),
            "initial_peak_process_memory_mib": (
                initial_memory
            ),
            "final_peak_process_memory_mib": (
                final_memory
            ),
        },
        "limitations": [
            (
                "Synthetic enterprise context is used "
                "rather than retrieved benchmark documents."
            ),
            (
                "Expected answer matching is a lexical "
                "smoke check, not factuality evaluation."
            ),
            (
                "Ten measurements per workload provide "
                "exploratory P95 and P99 estimates."
            ),
            (
                "Generation throughput includes prompt "
                "processing and is not isolated decode speed."
            ),
            (
                "Peak process memory is a cumulative "
                "high-water mark, not per-request allocation."
            ),
            (
                "Repeated prompts may benefit from "
                "runtime prefix or context reuse."
            ),
            (
                "Different workloads use different "
                "controlled policy values."
            ),
            (
                "The benchmark is sequential and does "
                "not measure concurrent serving capacity."
            ),
            (
                "Warmup measurements are excluded "
                "from workload latency summaries."
            ),
            (
                "Model initialisation is excluded "
                "from individual request latency."
            ),
        ],
    }

    write_report(report)

    print_summary(summaries)

    print("\n" + "=" * 78)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 78)

    print(f"Measured runs: {len(records)}")
    print(f"Warmup runs: {len(warmup_records)}")

    print(
        "Measurement duration: "
        f"{measurement_seconds:.2f} seconds"
    )

    print(
        "Total benchmark duration: "
        f"{total_seconds:.2f} seconds"
    )

    print(
        "Expected answer matches: "
        f"{total_matches}/{len(records)}"
    )

    print(
        "Expected answer match rate: "
        f"{total_matches / len(records):.2%}"
    )

    print(
        "Peak process memory: "
        f"{final_memory:.2f} MiB"
    )

    print("Model integrity after benchmark: PASSED")

    print(
        "Report saved to: "
        f"{OUTPUT_FILE.relative_to(PROJECT_DIR)}"
    )

    print(
        "Report SHA256: "
        f"{sha256_file(OUTPUT_FILE)}"
    )

    print("\nBENCHMARK EXECUTION: PASSED")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nBenchmark interrupted by user.")
        raise SystemExit(130)

    except Exception as error:

        print(f"\nBENCHMARK FAILED: {error}")
        raise SystemExit(1)
