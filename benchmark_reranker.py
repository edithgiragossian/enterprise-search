
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from verify_reranker import (
    MODEL_NAME,
    MODEL_REVISION,
    EXPECTED_WEIGHTS_SHA256,
    MAX_LENGTH,
    ALLOWED_FILES,
)


PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "chunks"
    / "fixed_v2_B.jsonl"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "evaluation"
    / "reranker_cpu_benchmark.json"
)

EXPECTED_SOURCE_HASH = (
    "e9aa55142199ddb539d6217a72612d6cc"
    "7d995efc4189d64ae675c4ad7a85493"
)

EXPECTED_CHUNKS = 11999

BATCH_SIZES = (1, 2, 4, 8, 16)
CANDIDATE_DEPTHS = (10, 20, 40)

REPETITIONS = 3
RANDOM_SEED = 42

QUERY = "What are the requirements for model deployment?"

SCORE_RTOL = 1e-5
SCORE_ATOL = 1e-4


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_candidates():
    require(
        SOURCE_FILE.is_file(),
        "Source chunk file is missing.",
    )

    require(
        sha256_file(SOURCE_FILE) == EXPECTED_SOURCE_HASH,
        "Source fingerprint mismatch.",
    )

    with SOURCE_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    require(
        len(chunks) == EXPECTED_CHUNKS,
        "Unexpected source chunk count.",
    )

    chunk_ids = set()

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        text = chunk["text"]

        require(
            chunk_id not in chunk_ids,
            "Duplicate chunk ID.",
        )

        require(
            isinstance(text, str) and text.strip(),
            "Invalid chunk text.",
        )

        actual_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        require(
            actual_hash == chunk["chunk_sha256"],
            "Chunk text fingerprint mismatch.",
        )

        chunk_ids.add(chunk_id)

    chunks.sort(key=lambda chunk: chunk["chunk_id"])

    candidates = random.Random(
        RANDOM_SEED
    ).sample(
        chunks,
        max(CANDIDATE_DEPTHS),
    )

    return candidates


def load_model():
    model_path = Path(
        snapshot_download(
            repo_id=MODEL_NAME,
            revision=MODEL_REVISION,
            allow_patterns=ALLOWED_FILES,
            local_files_only=True,
            token=False,
        )
    )

    weights_path = model_path / "model.safetensors"

    require(
        weights_path.is_file(),
        "Model weights are missing.",
    )

    require(
        sha256_file(weights_path)
        == EXPECTED_WEIGHTS_SHA256,
        "Model weights fingerprint mismatch.",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
    )

    model.to("cpu")
    model.eval()

    require(
        model.config.num_labels == 1,
        "Unexpected model output configuration.",
    )

    require(
        model.config.max_position_embeddings
        >= MAX_LENGTH,
        "Unsupported maximum sequence length.",
    )

    return tokenizer, model, weights_path


def profile_pair_lengths(tokenizer, candidates):
    lengths = []

    for candidate in candidates:
        encoded = tokenizer(
            QUERY,
            candidate["text"],
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )

        lengths.append(len(encoded["input_ids"]))

    return {
        "minimum_tokens": min(lengths),
        "maximum_tokens": max(lengths),
        "mean_tokens": statistics.mean(lengths),
        "truncated_pairs": sum(
            length > MAX_LENGTH
            for length in lengths
        ),
        "pair_token_counts": lengths,
    }


def score_candidates(
    tokenizer,
    model,
    candidates,
    batch_size,
):
    scores = []

    tokenisation_seconds = 0.0
    inference_seconds = 0.0

    start = time.perf_counter()

    for offset in range(
        0,
        len(candidates),
        batch_size,
    ):
        batch = candidates[
            offset:offset + batch_size
        ]

        token_start = time.perf_counter()

        inputs = tokenizer(
            [QUERY] * len(batch),
            [item["text"] for item in batch],
            padding=True,
            truncation="only_second",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        tokenisation_seconds += (
            time.perf_counter() - token_start
        )

        require(
            inputs["input_ids"].shape[1]
            <= MAX_LENGTH,
            "Input exceeds model token limit.",
        )

        inference_start = time.perf_counter()

        with torch.inference_mode():
            logits = model(**inputs).logits

        inference_seconds += (
            time.perf_counter() - inference_start
        )

        require(
            tuple(logits.shape) == (len(batch), 1),
            "Unexpected output shape.",
        )

        scores.extend(
            logits.squeeze(-1).tolist()
        )

    elapsed = time.perf_counter() - start

    require(
        len(scores) == len(candidates),
        "Score count mismatch.",
    )

    require(
        all(math.isfinite(score) for score in scores),
        "Nonfinite relevance score.",
    )

    require(
        elapsed > 0,
        "Invalid benchmark duration.",
    )

    return {
        "scores": scores,
        "total_ms": elapsed * 1000,
        "tokenisation_ms": (
            tokenisation_seconds * 1000
        ),
        "inference_ms": inference_seconds * 1000,
        "pairs_per_second": (
            len(candidates) / elapsed
        ),
    }


def rank_candidates(candidates, scores):
    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: (
            -item[1],
            item[0]["chunk_id"],
        ),
    )

    return [
        candidate["chunk_id"]
        for candidate, _ in ranked
    ]


def compare_scores(reference, actual):
    reference_array = np.asarray(
        reference,
        dtype=np.float64,
    )

    actual_array = np.asarray(
        actual,
        dtype=np.float64,
    )

    require(
        reference_array.shape == actual_array.shape,
        "Score comparison shape mismatch.",
    )

    maximum_difference = float(
        np.max(
            np.abs(
                reference_array - actual_array
            )
        )
    )

    consistent = bool(
        np.allclose(
            reference_array,
            actual_array,
            rtol=SCORE_RTOL,
            atol=SCORE_ATOL,
        )
    )

    return consistent, maximum_difference


def summarise_configuration(
    depth,
    batch_size,
    runs,
):
    latencies = [
        run["total_ms"]
        for run in runs
    ]

    mean_ms = statistics.mean(latencies)

    return {
        "candidate_depth": depth,
        "batch_size": batch_size,
        "repetitions": len(runs),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(latencies),
        "minimum_ms": min(latencies),
        "maximum_ms": max(latencies),
        "mean_tokenisation_ms": statistics.mean(
            run["tokenisation_ms"]
            for run in runs
        ),
        "mean_inference_ms": statistics.mean(
            run["inference_ms"]
            for run in runs
        ),
        "pairs_per_second": (
            depth / (mean_ms / 1000)
        ),
        "score_consistency": all(
            run["score_consistency"]
            for run in runs
        ),
        "ranking_stability": all(
            run["ranking_stability"]
            for run in runs
        ),
        "maximum_score_difference": max(
            run["maximum_score_difference"]
            for run in runs
        ),
        "runs": runs,
    }


def write_report(report):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_FILE.with_suffix(
        ".json.tmp"
    )

    require(
        not temporary_path.exists(),
        "Temporary benchmark report already exists.",
    )

    try:
        with temporary_path.open(
            "x",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

            file.write("\n")

        temporary_path.replace(OUTPUT_FILE)

    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def main():
    print("=" * 75)
    print("CROSS-ENCODER CPU BENCHMARK")
    print("=" * 75)

    print(f"Model: {MODEL_NAME}")
    print(f"Revision: {MODEL_REVISION}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Repetitions: {REPETITIONS}")

    candidates = load_candidates()

    load_start = time.perf_counter()

    tokenizer, model, weights_path = load_model()

    loading_seconds = (
        time.perf_counter() - load_start
    )

    print(f"Model loading: {loading_seconds:.3f}s")
    print("Offline model loading: PASSED")

    token_profile = profile_pair_lengths(
        tokenizer,
        candidates,
    )

    print("\nTOKEN LENGTH PROFILE")
    print("-" * 75)

    print(
        f"Minimum tokens: "
        f"{token_profile['minimum_tokens']}"
    )

    print(
        f"Maximum tokens: "
        f"{token_profile['maximum_tokens']}"
    )

    print(
        f"Mean tokens: "
        f"{token_profile['mean_tokens']:.2f}"
    )

    print(
        f"Pairs requiring truncation: "
        f"{token_profile['truncated_pairs']}"
    )

    print("\nWARM-UP PHASE")
    print("-" * 75)

    for batch_size in BATCH_SIZES:
        score_candidates(
            tokenizer,
            model,
            candidates[:batch_size],
            batch_size,
        )

        print(
            f"Batch size {batch_size}: completed"
        )

    references = {}

    print("\nREFERENCE SCORE GENERATION")
    print("-" * 75)

    for depth in CANDIDATE_DEPTHS:
        reference = score_candidates(
            tokenizer,
            model,
            candidates[:depth],
            batch_size=1,
        )

        references[depth] = reference["scores"]

        print(
            f"Depth {depth}: reference generated"
        )

    configurations = [
        (depth, batch_size)
        for depth in CANDIDATE_DEPTHS
        for batch_size in BATCH_SIZES
    ]

    measurements = {
        configuration: []
        for configuration in configurations
    }

    rng = random.Random(RANDOM_SEED)

    print("\nMEASURED BENCHMARK")
    print("-" * 75)

    measurement_start = time.perf_counter()

    for repetition in range(
        1,
        REPETITIONS + 1,
    ):
        execution_order = configurations.copy()
        rng.shuffle(execution_order)

        for depth, batch_size in execution_order:
            selected = candidates[:depth]

            result = score_candidates(
                tokenizer,
                model,
                selected,
                batch_size,
            )

            reference_scores = references[depth]

            consistent, difference = compare_scores(
                reference_scores,
                result["scores"],
            )

            reference_ranking = rank_candidates(
                selected,
                reference_scores,
            )

            actual_ranking = rank_candidates(
                selected,
                result["scores"],
            )

            result.update({
                "repetition": repetition,
                "score_consistency": consistent,
                "maximum_score_difference": difference,
                "ranking_stability": (
                    actual_ranking
                    == reference_ranking
                ),
                "ranked_chunk_ids": actual_ranking,
            })

            measurements[
                (depth, batch_size)
            ].append(result)

            print(
                f"Run {repetition}/{REPETITIONS} | "
                f"Depth {depth:2d} | "
                f"Batch {batch_size:2d} | "
                f"{result['total_ms']:9.2f} ms | "
                f"{result['pairs_per_second']:7.2f} pairs/s"
            )

    measurement_seconds = (
        time.perf_counter() - measurement_start
    )

    summaries = [
        summarise_configuration(
            depth,
            batch_size,
            measurements[(depth, batch_size)],
        )
        for depth, batch_size in configurations
    ]

    print("\n" + "=" * 75)
    print("COMPARATIVE CPU BENCHMARK RESULTS")
    print("=" * 75)

    print(
        f"{'Depth':>5} "
        f"{'Batch':>5} "
        f"{'Mean ms':>12} "
        f"{'Pairs/s':>10} "
        f"{'Scores':>10} "
        f"{'Ranking':>10}"
    )

    print("-" * 75)

    for summary in summaries:
        score_status = (
            "PASS"
            if summary["score_consistency"]
            else "REVIEW"
        )

        ranking_status = (
            "PASS"
            if summary["ranking_stability"]
            else "REVIEW"
        )

        print(
            f"{summary['candidate_depth']:5d} "
            f"{summary['batch_size']:5d} "
            f"{summary['mean_ms']:12.2f} "
            f"{summary['pairs_per_second']:10.2f} "
            f"{score_status:>10} "
            f"{ranking_status:>10}"
        )

    print("\nFASTEST VALID CONFIGURATIONS")
    print("-" * 75)

    best_configurations = {}

    for depth in CANDIDATE_DEPTHS:
        eligible = [
            summary
            for summary in summaries
            if (
                summary["candidate_depth"] == depth
                and summary["score_consistency"]
                and summary["ranking_stability"]
            )
        ]

        if not eligible:
            print(
                f"Depth {depth}: manual review required"
            )

            best_configurations[str(depth)] = None
            continue

        best = min(
            eligible,
            key=lambda summary: summary["mean_ms"],
        )

        best_configurations[str(depth)] = {
            "batch_size": best["batch_size"],
            "mean_ms": best["mean_ms"],
            "pairs_per_second": best[
                "pairs_per_second"
            ],
        }

        print(
            f"Depth {depth}: "
            f"batch {best['batch_size']} | "
            f"{best['mean_ms']:.2f} ms | "
            f"{best['pairs_per_second']:.2f} pairs/s"
        )

    measured_runs = sum(
        len(runs)
        for runs in measurements.values()
    )

    measured_pairs = sum(
        depth * len(runs)
        for (depth, _), runs in measurements.items()
    )

    require(
        measured_runs
        == len(configurations) * REPETITIONS,
        "Incomplete benchmark execution.",
    )

    require(
        sha256_file(SOURCE_FILE)
        == EXPECTED_SOURCE_HASH,
        "Source fingerprint changed.",
    )

    require(
        sha256_file(weights_path)
        == EXPECTED_WEIGHTS_SHA256,
        "Model weights fingerprint changed.",
    )

    numerical_validation = all(
        summary["score_consistency"]
        for summary in summaries
    )

    ranking_validation = all(
        summary["ranking_stability"]
        for summary in summaries
    )

    report = {
        "schema_version": 1,
        "benchmark_type": "reranker_cpu_inference",
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "weights_sha256": EXPECTED_WEIGHTS_SHA256,
        "source_sha256": EXPECTED_SOURCE_HASH,
        "device": "cpu",
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "max_length": MAX_LENGTH,
        "query": QUERY,
        "random_seed": RANDOM_SEED,
        "batch_sizes": list(BATCH_SIZES),
        "candidate_depths": list(CANDIDATE_DEPTHS),
        "repetitions": REPETITIONS,
        "score_rtol": SCORE_RTOL,
        "score_atol": SCORE_ATOL,
        "model_loading_seconds": loading_seconds,
        "token_profile": token_profile,
        "candidate_chunk_ids": [
            candidate["chunk_id"]
            for candidate in candidates
        ],
        "measured_runs": measured_runs,
        "measured_pairs": measured_pairs,
        "measurement_seconds": measurement_seconds,
        "score_consistency": numerical_validation,
        "ranking_stability": ranking_validation,
        "best_configurations": best_configurations,
        "configurations": summaries,
        "limitations": [
            "Single exploratory query.",
            "Deterministic random corpus sample.",
            "No formal relevance judgments.",
            "Three repetitions per configuration.",
            "Sequential CPU inference.",
            "No concurrent serving measurements.",
            "Model loading and warm-up excluded.",
            "Batch padding can affect latency.",
            "Small numerical differences are tolerated.",
            "Exact ranking differences require review.",
        ],
    }

    write_report(report)

    print("\n" + "=" * 75)
    print("FINAL VALIDATION")
    print("=" * 75)

    print(f"Configurations: {len(configurations)}")
    print(f"Measured runs: {measured_runs}")
    print(f"Measured query-passage pairs: {measured_pairs}")

    print(
        f"Measurement duration: "
        f"{measurement_seconds:.2f}s"
    )

    print(
        "Score consistency: "
        + (
            "PASSED"
            if numerical_validation
            else "REVIEW REQUIRED"
        )
    )

    print(
        "Ranking stability: "
        + (
            "PASSED"
            if ranking_validation
            else "REVIEW REQUIRED"
        )
    )

    print("Source fingerprint: PASSED")
    print("Model fingerprint: PASSED")
    print(f"Report: {OUTPUT_FILE}")
    print(f"Report SHA256: {sha256_file(OUTPUT_FILE)}")
    print("Benchmark execution: COMPLETED")

    if numerical_validation and ranking_validation:
        print("Benchmark validation: PASSED")
    else:
        print("Benchmark validation: REVIEW REQUIRED")

    print("=" * 75)


if __name__ == "__main__":
    main()
