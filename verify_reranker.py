
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import math
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

MODEL_REVISION = (
    "ce0834f22110de6d9222af7a7a03628121708969"
)

EXPECTED_WEIGHTS_SHA256 = (
    "821d1aa69520101d6e0737f78a042ae25b"
    "19e5cb9160701909d10434f4aeb0ae"
)

MAX_LENGTH = 512

ALLOWED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "README.md",
]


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


def main():
    print("=" * 70)
    print("CROSS-ENCODER MODEL VERIFICATION")
    print("=" * 70)

    print(f"Model: {MODEL_NAME}")
    print(f"Revision: {MODEL_REVISION}")
    print(f"PyTorch version: {torch.__version__}")
    print("Execution device: CPU")

    print("\nDownloading approved model files...")

    download_start = time.perf_counter()

    model_path = Path(
        snapshot_download(
            repo_id=MODEL_NAME,
            revision=MODEL_REVISION,
            allow_patterns=ALLOWED_FILES,
            token=False,
            max_workers=2,
        )
    )

    download_seconds = (
        time.perf_counter() - download_start
    )

    weights_path = model_path / "model.safetensors"

    require(
        weights_path.is_file(),
        "Safetensors weights are missing.",
    )

    actual_hash = sha256_file(weights_path)

    require(
        actual_hash == EXPECTED_WEIGHTS_SHA256,
        "Model weights checksum mismatch.",
    )

    print(f"Cache path: {model_path}")
    print(f"Weights SHA256: {actual_hash}")
    print("Weights integrity: PASSED")

    print(
        f"Weights size: "
        f"{weights_path.stat().st_size / 1024**2:.2f} MiB"
    )

    print(
        f"Download/cache time: "
        f"{download_seconds:.2f}s"
    )

    print("\nLoading model from local cache...")

    load_start = time.perf_counter()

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

    load_seconds = (
        time.perf_counter() - load_start
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    require(
        model.config.num_labels == 1,
        "Expected one relevance score per pair.",
    )

    require(
        all(
            parameter.device.type == "cpu"
            for parameter in model.parameters()
        ),
        "Model is not fully loaded on CPU.",
    )

    require(
        model.config.max_position_embeddings
        >= MAX_LENGTH,
        "Model does not support the configured length.",
    )

    print(f"Parameters: {parameter_count:,}")
    print(f"Maximum input length: {MAX_LENGTH}")
    print(f"Model loading time: {load_seconds:.3f}s")
    print("Local model loading: PASSED")

    query = "How do employees reset their passwords?"

    passages = [
        (
            "Employees can reset their passwords "
            "through the IT helpdesk or the "
            "self-service password reset portal."
        ),
        (
            "Employees receive annual leave "
            "according to the HR leave policy."
        ),
        (
            "Finance requires expense claims "
            "to be submitted within 30 days."
        ),
        (
            "Multi-factor authentication is "
            "required for corporate accounts."
        ),
    ]

    inputs = tokenizer(
        [query] * len(passages),
        passages,
        padding=True,
        truncation="only_second",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    inference_start = time.perf_counter()

    with torch.inference_mode():
        logits = model(**inputs).logits

    inference_ms = (
        time.perf_counter() - inference_start
    ) * 1000

    require(
        tuple(logits.shape) == (len(passages), 1),
        f"Unexpected output shape: {logits.shape}",
    )

    scores = logits.squeeze(-1).tolist()

    require(
        all(math.isfinite(score) for score in scores),
        "Nonfinite relevance score detected.",
    )

    ranking = sorted(
        range(len(passages)),
        key=lambda index: (-scores[index], index),
    )

    print("\nRELEVANCE RANKING")
    print("-" * 70)
    print(f"Query: {query}")

    for rank, index in enumerate(ranking, start=1):
        print(
            f"\nRank {rank} | "
            f"Raw relevance score: {scores[index]:.6f}"
        )
        print(passages[index])

    require(
        ranking[0] == 0,
        "Expected relevant password passage "
        "was not ranked first.",
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Passages scored: {len(passages)}")
    print(f"Inference latency: {inference_ms:.2f} ms")
    print("Finite scores: PASSED")
    print("Expected relevance ranking: PASSED")
    print("CPU execution: PASSED")
    print("Model compatibility: PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
