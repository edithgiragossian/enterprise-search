
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import llama_cpp
from llama_cpp import Llama


PROJECT_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Qwen2.5-1.5B-Instruct"
MODEL_REPOSITORY = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_REVISION = "a615a81362316d7b9f5a7a9c4313adfdf9b54588"

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "qwen"
    / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)

EXPECTED_SHA256 = (
    "6a1a2eb6d15622bf3c96857206351ba97"
    "e1af16c30d7a74ee38970e434e9407e"
)

EXPECTED_RUNTIME_VERSION = "0.3.16"

CONTEXT_SIZE = 4096
CPU_THREADS = 8
BATCH_SIZE = 256
GPU_LAYERS = 0
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.0
RANDOM_SEED = 42


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def peak_memory_mib():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    if platform.system() == "Darwin":
        return usage / (1024 ** 2)

    return usage / 1024


def verify_model_file():
    require(MODEL_PATH.is_file(), "Model file does not exist.")

    with MODEL_PATH.open("rb") as file:
        header = file.read(4)

    require(header == b"GGUF", "Invalid GGUF file header.")

    start = time.perf_counter()
    actual_hash = sha256_file(MODEL_PATH)
    duration = time.perf_counter() - start

    require(
        actual_hash == EXPECTED_SHA256,
        "Model SHA256 verification failed.",
    )

    print("\n=== MODEL INTEGRITY ===")
    print("Model:", MODEL_NAME)
    print("Repository:", MODEL_REPOSITORY)
    print("Revision:", MODEL_REVISION)
    print("File:", MODEL_PATH)
    print("Format: GGUF")
    print("Size bytes:", MODEL_PATH.stat().st_size)
    print("Size MiB:", round(MODEL_PATH.stat().st_size / 1024 ** 2, 2))
    print("SHA256:", actual_hash)
    print("Checksum duration:", round(duration, 3), "seconds")
    print("Integrity verification: PASSED")


def verify_runtime():
    require(
        llama_cpp.__version__ == EXPECTED_RUNTIME_VERSION,
        "Unexpected llama-cpp-python version.",
    )

    print("\n=== RUNTIME ===")
    print("Version:", llama_cpp.__version__)
    print("Architecture:", platform.machine())
    print("GPU offload available:", llama_cpp.llama_supports_gpu_offload())
    print("Configured GPU layers:", GPU_LAYERS)
    print("CPU threads:", CPU_THREADS)
    print("Context size:", CONTEXT_SIZE)
    print("Batch size:", BATCH_SIZE)

    print(
        llama_cpp.llama_print_system_info().decode(
            "utf-8", errors="replace"
        )
    )


def generate_response(model, messages, label):
    start = time.perf_counter()

    response = model.create_chat_completion(
        messages=messages,
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        seed=RANDOM_SEED,
        stream=False,
    )

    elapsed = time.perf_counter() - start

    require(
        bool(response.get("choices")),
        "Model returned no completion choices.",
    )

    choice = response["choices"][0]
    answer = choice["message"]["content"]

    require(
        isinstance(answer, str) and bool(answer.strip()),
        "Model returned an empty answer.",
    )

    usage = response.get("usage", {})

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens = usage.get("total_tokens", 0)

    require(prompt_tokens > 0, "Invalid prompt token count.")
    require(completion_tokens > 0, "Invalid completion token count.")

    require(
        completion_tokens <= MAX_NEW_TOKENS,
        "Generation exceeded the configured token limit.",
    )

    require(
        total_tokens == prompt_tokens + completion_tokens,
        "Inconsistent token accounting.",
    )

    require(
        total_tokens <= CONTEXT_SIZE,
        "Generation exceeded the context window.",
    )

    result = {
        "test": label,
        "answer": answer.strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_seconds": round(elapsed, 4),
        "effective_completion_tokens_per_second": round(
            completion_tokens / elapsed, 2
        ),
        "peak_process_memory_mib": round(peak_memory_mib(), 2),
    }

    print(f"\n=== {label.upper()} ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    return result


def main():
    verify_model_file()
    verify_runtime()

    model = None

    try:
        print("\n=== MODEL LOADING ===")

        start = time.perf_counter()

        model = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=CONTEXT_SIZE,
            n_threads=CPU_THREADS,
            n_threads_batch=CPU_THREADS,
            n_batch=BATCH_SIZE,
            n_gpu_layers=GPU_LAYERS,
            offload_kqv=False,
            seed=RANDOM_SEED,
            use_mmap=True,
            use_mlock=False,
            verbose=True,
        )

        load_duration = time.perf_counter() - start

        require(
            model.n_ctx() == CONTEXT_SIZE,
            "Unexpected model context size.",
        )

        print("\n=== MODEL METADATA ===")

        metadata = model.metadata

        for key in (
            "general.name",
            "general.architecture",
            "general.file_type",
            "qwen2.context_length",
            "qwen2.embedding_length",
            "qwen2.block_count",
        ):
            print(f"{key}: {metadata.get(key, 'Unavailable')}")

        print("Model loading seconds:", round(load_duration, 4))
        print("Peak memory MiB:", round(peak_memory_mib(), 2))

        generate_response(
            model,
            [
                {
                    "role": "system",
                    "content": "You are a concise technical assistant.",
                },
                {
                    "role": "user",
                    "content": (
                        "Explain retrieval-augmented generation "
                        "in two short sentences."
                    ),
                },
            ],
            "General generation test",
        )

        model.reset()

        controlled_result = generate_response(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "Answer using only the supplied context. "
                        "Do not invent information. "
                        "Provide a short answer."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Context: Employees must submit expense "
                        "claims within 30 days of the expense.\n\n"
                        "Question: Within how many days must "
                        "employees submit expense claims?"
                    ),
                },
            ],
            "Controlled context test",
        )

        require(
            "30" in controlled_result["answer"],
            "Controlled context answer did not contain the expected value.",
        )

        print("\n=== FINAL VERIFICATION ===")
        print("Model integrity: PASSED")
        print("Runtime compatibility: PASSED")
        print("Model loading: PASSED")
        print("General generation: PASSED")
        print("Controlled context smoke test: PASSED")
        print("Token accounting: PASSED")
        print("Configured GPU layers:", GPU_LAYERS)
        print("Peak process memory MiB:", round(peak_memory_mib(), 2))
        print("LOCAL LLM VERIFICATION: PASSED")

    finally:
        if model is not None:
            model.close()


if __name__ == "__main__":
    main()
