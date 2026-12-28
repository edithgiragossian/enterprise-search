
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import platform
import threading
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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

DEFAULT_CONTEXT_SIZE = 4096
MAX_CONTEXT_SIZE = 32768
DEFAULT_CPU_THREADS = 8
DEFAULT_BATCH_SIZE = 256
DEFAULT_GPU_LAYERS = 0
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 40
DEFAULT_REPEAT_PENALTY = 1.1
DEFAULT_SEED = 42

MAX_MESSAGE_CHARACTERS = 100_000

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise and accurate technical assistant. "
    "Do not invent information. "
    "When information is insufficient, acknowledge uncertainty."
)

RESERVED_MARKERS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
)


class LocalLLMError(RuntimeError):
    """Base exception for local language model failures."""


class ModelIntegrityError(LocalLLMError):
    """Raised when model integrity verification fails."""


class ModelInitialisationError(LocalLLMError):
    """Raised when the model cannot be initialised."""


class ContextWindowError(ValueError):
    """Raised when a request exceeds the context budget."""


class GenerationError(LocalLLMError):
    """Raised when local generation fails."""


def validate_integer(
    name: str,
    value: int,
    minimum: int,
    maximum: int,
) -> int:

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}."
        )

    return value


def validate_number(
    name: str,
    value: float,
    minimum: float,
    maximum: float,
) -> float:

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}."
        )

    return value


def validate_text(name: str, value: str) -> str:

    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")

    if not value.strip():
        raise ValueError(f"{name} cannot be empty.")

    if len(value) > MAX_MESSAGE_CHARACTERS:
        raise ValueError(f"{name} exceeds the character limit.")

    for marker in RESERVED_MARKERS:
        if marker in value:
            raise ValueError(
                f"{name} contains a reserved model control marker."
            )

    return value


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def peak_process_memory_mib() -> float:

    usage = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    if platform.system() == "Darwin":
        return usage / (1024 ** 2)

    return usage / 1024


def verify_model_integrity(
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:

    model_path = Path(model_path)

    if not model_path.is_file():
        raise ModelIntegrityError(
            f"Model file not found: {model_path}"
        )

    start = time.perf_counter()

    try:
        with model_path.open("rb") as file:
            header = file.read(8)

        if len(header) != 8 or header[:4] != b"GGUF":
            raise ModelIntegrityError(
                "Invalid GGUF model header."
            )

        gguf_version = int.from_bytes(
            header[4:8],
            byteorder="little",
        )

        if gguf_version != 3:
            raise ModelIntegrityError(
                f"Unexpected GGUF version: {gguf_version}"
            )

        actual_hash = sha256_file(model_path)

        if actual_hash != EXPECTED_SHA256:
            raise ModelIntegrityError(
                "Model SHA256 verification failed."
            )

        return {
            "model_name": MODEL_NAME,
            "repository": MODEL_REPOSITORY,
            "revision": MODEL_REVISION,
            "sha256": actual_hash,
            "gguf_version": gguf_version,
            "file_size_bytes": model_path.stat().st_size,
            "verification_ms": (
                time.perf_counter() - start
            ) * 1000,
        }

    except OSError as exc:
        raise ModelIntegrityError(
            f"Unable to read model file: {exc}"
        ) from exc


@dataclass(frozen=True)
class GenerationConfig:

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY
    seed: int = DEFAULT_SEED

    def __post_init__(self):

        validate_integer(
            "max_new_tokens",
            self.max_new_tokens,
            1,
            MAX_CONTEXT_SIZE - 1,
        )

        validate_number(
            "temperature",
            self.temperature,
            0.0,
            2.0,
        )

        validate_number(
            "top_p",
            self.top_p,
            0.000001,
            1.0,
        )

        validate_integer(
            "top_k",
            self.top_k,
            0,
            151936,
        )

        validate_number(
            "repeat_penalty",
            self.repeat_penalty,
            0.1,
            3.0,
        )

        validate_integer(
            "seed",
            self.seed,
            0,
            4294967294,
        )


class StructuredGenerationError(GenerationError):
    """Raised when constrained output cannot be accepted."""


def prepare_json_schema(schema: dict[str, Any]) -> str:
    """Accept a bounded, deliberately restricted JSON schema subset."""
    def check(node, depth=0):
        if depth > 12 or not isinstance(node, dict):
            raise ValueError("Invalid or excessively nested JSON schema.")
        kind = node.get("type")
        allowed = {
            "object": {"type", "properties", "required", "additionalProperties"},
            "array": {"type", "items", "minItems", "maxItems"},
            "string": {"type", "enum"},
            "boolean": {"type"},
        }
        if not isinstance(kind, str) or kind not in allowed or set(node) - allowed[kind]:
            raise ValueError("Unsupported JSON schema type or keyword.")
        if kind == "object":
            props = node.get("properties")
            required = node.get("required")
            if (not isinstance(props, dict) or not props or len(props) > 32
                or not all(isinstance(k, str) and k for k in props)
                or not isinstance(required, list)
                or not all(isinstance(k, str) for k in required)
                or len(required) != len(props) or set(required) != set(props)
                or node.get("additionalProperties") is not False):
                raise ValueError("Objects require all declared properties and no extras.")
            for child in props.values():
                check(child, depth + 1)
        elif kind == "array":
            low = validate_integer("minItems", node.get("minItems", 0), 0, 100)
            validate_integer("maxItems", node.get("maxItems", 100), low, 100)
            check(node.get("items"), depth + 1)
        elif kind == "string" and "enum" in node:
            values = node["enum"]
            if (not isinstance(values, list) or not values or len(values) > 100
                or not all(isinstance(v, str) for v in values)
                or len(set(values)) != len(values)):
                raise ValueError("Invalid string enum.")
    check(schema)
    if schema["type"] != "object":
        raise ValueError("Structured output requires a root object.")
    encoded = json.dumps(schema, ensure_ascii=True, allow_nan=False)
    if len(encoded) > 32768:
        raise ValueError("JSON schema exceeds size limit.")
    return encoded


def parse_structured_output(answer: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Independently validate the supported schema subset after decoding."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON property.")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("Nonstandard JSON constant.")

    def check(value, node):
        kind = node["type"]
        if kind == "object":
            if not isinstance(value, dict) or set(value) != set(node["properties"]):
                raise ValueError("Unexpected object properties.")
            for key, child in node["properties"].items():
                check(value[key], child)
        elif kind == "array":
            if not isinstance(value, list) or not node.get("minItems", 0) <= len(value) <= node.get("maxItems", 100):
                raise ValueError("Invalid array or array length.")
            for item in value:
                check(item, node["items"])
        elif kind == "string":
            if not isinstance(value, str) or ("enum" in node and value not in node["enum"]):
                raise ValueError("Invalid string or enum value.")
        elif kind == "boolean" and type(value) is not bool:
            raise ValueError("Expected boolean.")
    try:
        value = json.loads(answer, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        check(value, schema)
        return value
    except (ValueError, RecursionError) as exc:
        raise StructuredGenerationError(f"Invalid structured output: {exc}") from exc


class LocalLLMEngine:

    def __init__(
        self,
        context_size: int = DEFAULT_CONTEXT_SIZE,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        gpu_layers: int = DEFAULT_GPU_LAYERS,
        verbose: bool = False,
    ):

        start = time.perf_counter()

        self._model = None
        self._closed = False
        self._lock = threading.RLock()

        self.context_size = validate_integer(
            "context_size",
            context_size,
            512,
            MAX_CONTEXT_SIZE,
        )

        self.cpu_threads = validate_integer(
            "cpu_threads",
            cpu_threads,
            1,
            os.cpu_count() or 1,
        )

        self.batch_size = validate_integer(
            "batch_size",
            batch_size,
            1,
            self.context_size,
        )

        self.gpu_layers = validate_integer(
            "gpu_layers",
            gpu_layers,
            0,
            0,
        )

        if not isinstance(verbose, bool):
            raise ValueError("verbose must be a boolean.")

        self.verbose = verbose

        if llama_cpp.__version__ != EXPECTED_RUNTIME_VERSION:
            raise ModelInitialisationError(
                "Unexpected llama-cpp-python version. "
                f"Expected {EXPECTED_RUNTIME_VERSION}, "
                f"received {llama_cpp.__version__}."
            )

        self.integrity = verify_model_integrity()

        try:

            model_start = time.perf_counter()

            self._model = Llama(
                model_path=str(MODEL_PATH),
                n_ctx=self.context_size,
                n_threads=self.cpu_threads,
                n_threads_batch=self.cpu_threads,
                n_batch=self.batch_size,
                n_gpu_layers=self.gpu_layers,
                offload_kqv=False,
                seed=DEFAULT_SEED,
                use_mmap=True,
                use_mlock=False,
                verbose=self.verbose,
            )

            self.model_loading_ms = (
                time.perf_counter() - model_start
            ) * 1000

            if self._model.n_ctx() != self.context_size:
                raise ModelInitialisationError(
                    "Unexpected runtime context size."
                )

            metadata = self._model.metadata

            if metadata.get("general.architecture") != "qwen2":
                raise ModelInitialisationError(
                    "Unexpected model architecture."
                )

            if metadata.get("general.name") != (
                "qwen2.5-1.5b-instruct"
            ):
                raise ModelInitialisationError(
                    "Unexpected model name."
                )

            if metadata.get("general.file_type") != "15":
                raise ModelInitialisationError(
                    "Unexpected model quantisation."
                )

            self.metadata = dict(metadata)

            self.initialisation_ms = (
                time.perf_counter() - start
            ) * 1000

        except BaseException as exc:

            self.close()

            if not isinstance(exc, Exception):
                raise

            if isinstance(exc, LocalLLMError):
                raise

            raise ModelInitialisationError(
                f"Unable to initialise local model: {exc}"
            ) from exc

    def _require_open(self):

        if self._closed or self._model is None:
            raise LocalLLMError(
                "The local language model engine is closed."
            )

    def model_info(self) -> dict[str, Any]:

        with self._lock:

            self._require_open()

            return {
                "model_name": MODEL_NAME,
                "repository": MODEL_REPOSITORY,
                "revision": MODEL_REVISION,
                "sha256": self.integrity["sha256"],
                "quantisation": "Q4_K_M",
                "runtime": "llama-cpp-python",
                "runtime_version": llama_cpp.__version__,
                "architecture": platform.machine(),
                "context_size": self.context_size,
                "native_context_size": int(
                    self.metadata["qwen2.context_length"]
                ),
                "cpu_threads": self.cpu_threads,
                "batch_size": self.batch_size,
                "gpu_layers": self.gpu_layers,
                "kv_cache_offload": False,
                "model_loading_ms": self.model_loading_ms,
                "initialisation_ms": self.initialisation_ms,
                "peak_process_memory_mib": (
                    peak_process_memory_mib()
                ),
            }

    @staticmethod
    def format_prompt(
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:

        prompt = validate_text("prompt", prompt)

        system_prompt = validate_text(
            "system_prompt",
            system_prompt,
        )

        return (
            "<|im_start|>system\n"
            + system_prompt
            + "<|im_end|>\n"
            + "<|im_start|>user\n"
            + prompt
            + "<|im_end|>\n"
            + "<|im_start|>assistant\n"
        )

    def _tokenize_prompt(
        self,
        prompt: str,
        system_prompt: str,
    ) -> list[int]:

        formatted = self.format_prompt(
            prompt,
            system_prompt,
        )

        tokens = self._model.tokenize(
            formatted.encode("utf-8"),
            add_bos=False,
            special=True,
        )

        if not tokens:
            raise GenerationError(
                "Prompt tokenisation returned no tokens."
            )

        return tokens

    def count_prompt_tokens(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> int:

        with self._lock:

            self._require_open()

            return len(
                self._tokenize_prompt(
                    prompt,
                    system_prompt,
                )
            )

    def context_budget(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        config: GenerationConfig | None = None,
    ) -> dict[str, Any]:

        if config is None:
            config = GenerationConfig()

        if not isinstance(config, GenerationConfig):
            raise ValueError(
                "config must be a GenerationConfig instance."
            )

        prompt_tokens = self.count_prompt_tokens(
            prompt,
            system_prompt,
        )

        required_tokens = (
            prompt_tokens + config.max_new_tokens
        )

        return {
            "context_size": self.context_size,
            "prompt_tokens": prompt_tokens,
            "reserved_completion_tokens": (
                config.max_new_tokens
            ),
            "required_tokens": required_tokens,
            "remaining_tokens": (
                self.context_size - required_tokens
            ),
            "fits_context": (
                required_tokens <= self.context_size
            ),
        }

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        config: GenerationConfig | None = None,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        if config is None:
            config = GenerationConfig()

        if not isinstance(config, GenerationConfig):
            raise ValueError(
                "config must be a GenerationConfig instance."
            )

        with self._lock:

            self._require_open()

            total_start = time.perf_counter()

            tokenisation_start = time.perf_counter()

            tokens = self._tokenize_prompt(
                prompt,
                system_prompt,
            )

            tokenisation_ms = (
                time.perf_counter() - tokenisation_start
            ) * 1000

            prompt_token_count = len(tokens)

            required_tokens = (
                prompt_token_count + config.max_new_tokens
            )

            if required_tokens > self.context_size:
                raise ContextWindowError(
                    f"Request requires {required_tokens} tokens "
                    f"but the context window supports "
                    f"{self.context_size} tokens."
                )

            schema_text = prepare_json_schema(json_schema) if json_schema is not None else None

            try:

                completion_options = {}
                schema_snapshot = None
                if json_schema is not None:
                    encoded_schema = schema_text
                    schema_snapshot = json.loads(encoded_schema)
                    try:
                        completion_options["grammar"] = llama_cpp.LlamaGrammar.from_json_schema(
                            encoded_schema, verbose=False
                        )
                    except Exception as exc:
                        raise StructuredGenerationError("Unable to compile JSON grammar.") from exc

                self._model.reset()

                generation_start = time.perf_counter()

                response = self._model.create_completion(
                    prompt=tokens,
                    max_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    repeat_penalty=config.repeat_penalty,
                    seed=config.seed,
                    stop=[
                        "<|im_end|>",
                        "<|endoftext|>",
                    ],
                    echo=False,
                    stream=False,
                    **completion_options,
                )

                generation_seconds = (
                    time.perf_counter() - generation_start
                )

                if not response.get("choices"):
                    raise GenerationError(
                        "The model returned no completion choices."
                    )

                choice = response["choices"][0]
                answer = choice.get("text")

                if not isinstance(answer, str):
                    raise GenerationError(
                        "Invalid generated answer type."
                    )

                answer = answer.strip()

                if not answer:
                    raise GenerationError(
                        "The model returned an empty answer."
                    )

                usage = response.get("usage", {})

                reported_prompt_tokens = usage.get(
                    "prompt_tokens"
                )

                completion_tokens = usage.get(
                    "completion_tokens"
                )

                total_tokens = usage.get("total_tokens")

                for value in (
                    reported_prompt_tokens,
                    completion_tokens,
                    total_tokens,
                ):
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value <= 0
                    ):
                        raise GenerationError(
                            "Invalid runtime token accounting."
                        )

                if reported_prompt_tokens != prompt_token_count:
                    raise GenerationError(
                        "Runtime prompt token count does not "
                        "match the pre-generation token count."
                    )

                if completion_tokens > config.max_new_tokens:
                    raise GenerationError(
                        "Completion exceeded its token budget."
                    )

                if total_tokens != (
                    reported_prompt_tokens + completion_tokens
                ):
                    raise GenerationError(
                        "Inconsistent runtime token accounting."
                    )

                if total_tokens > self.context_size:
                    raise GenerationError(
                        "Generation exceeded the context window."
                    )

                finish_reason = choice.get("finish_reason")

                if finish_reason not in ("stop", "length"):
                    raise GenerationError(
                        f"Unexpected finish reason: {finish_reason}"
                    )

                structured_output = None
                if schema_snapshot is not None:
                    if finish_reason != "stop":
                        raise StructuredGenerationError("Structured generation reached its token limit.")
                    structured_output = parse_structured_output(answer, schema_snapshot)

                total_ms = (
                    time.perf_counter() - total_start
                ) * 1000

                result = {
                    "answer": answer,
                    "model": {
                        "name": MODEL_NAME,
                        "revision": MODEL_REVISION,
                        "sha256": self.integrity["sha256"],
                        "quantisation": "Q4_K_M",
                        "runtime_version": llama_cpp.__version__,
                    },
                    "generation_parameters": {
                        "max_new_tokens": config.max_new_tokens,
                        "temperature": config.temperature,
                        "top_p": config.top_p,
                        "top_k": config.top_k,
                        "repeat_penalty": config.repeat_penalty,
                        "seed": config.seed,
                    },
                    "usage": {
                        "prompt_tokens": reported_prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "context_size": self.context_size,
                        "context_utilisation": (
                            total_tokens / self.context_size
                        ),
                    },
                    "finish_reason": finish_reason,
                    "reached_generation_limit": (
                        finish_reason == "length"
                    ),
                    "latency_ms": {
                        "tokenisation": tokenisation_ms,
                        "generation": generation_seconds * 1000,
                        "total": total_ms,
                    },
                    "effective_completion_tokens_per_second": (
                        completion_tokens / generation_seconds
                        if generation_seconds > 0
                        else 0.0
                    ),
                    "peak_process_memory_mib": (
                        peak_process_memory_mib()
                    ),
                }

                if schema_snapshot is not None:
                    result["structured_output"] = structured_output
                    result["output_format"] = "json_schema"
                return result

            except LocalLLMError:
                raise

            except Exception as exc:
                raise GenerationError(
                    f"Local generation failed: {exc}"
                ) from exc

    def close(self):

        with self._lock:

            if self._closed:
                return

            model = self._model

            self._model = None
            self._closed = True

            if model is not None:
                model.close()

    def __enter__(self):

        with self._lock:
            self._require_open()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

        return False


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Local enterprise LLM generation engine."
    )

    parser.add_argument("--prompt", type=str)

    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=DEFAULT_REPEAT_PENALTY,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=DEFAULT_CONTEXT_SIZE,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=DEFAULT_CPU_THREADS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        config = GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repeat_penalty=args.repeat_penalty,
            seed=args.seed,
        )

        validate_text(
            "system_prompt",
            args.system_prompt,
        )

        if args.prompt is not None:
            validate_text("prompt", args.prompt)

        with LocalLLMEngine(
            context_size=args.context_size,
            cpu_threads=args.cpu_threads,
            batch_size=args.batch_size,
            verbose=args.verbose,
        ) as engine:

            if not args.json or args.prompt is None:

                print("\n=== LOCAL LLM ENGINE ===")

                print(
                    json.dumps(
                        engine.model_info(),
                        indent=2,
                    )
                )

            def execute_prompt(prompt):

                result = engine.generate(
                    prompt=prompt,
                    system_prompt=args.system_prompt,
                    config=config,
                )

                if args.json:

                    print(
                        json.dumps(
                            result,
                            indent=2,
                            ensure_ascii=False,
                        )
                    )

                else:

                    print("\nAnswer:")
                    print(result["answer"])

                    print("\nGeneration statistics:")

                    print(
                        json.dumps(
                            {
                                "usage": result["usage"],
                                "finish_reason": (
                                    result["finish_reason"]
                                ),
                                "latency_ms": (
                                    result["latency_ms"]
                                ),
                                "effective_tokens_per_second": (
                                    result[
                                        "effective_completion_tokens_per_second"
                                    ]
                                ),
                                "peak_process_memory_mib": (
                                    result[
                                        "peak_process_memory_mib"
                                    ]
                                ),
                            },
                            indent=2,
                        )
                    )

            if args.prompt is not None:

                execute_prompt(args.prompt)

                return 0

            print(
                "\nInteractive mode. "
                "Type exit or quit to stop."
            )

            while True:

                try:
                    prompt = input("\nQuestion: ")
                except EOFError:
                    break

                if prompt.strip().lower() in (
                    "exit",
                    "quit",
                ):
                    break

                try:

                    execute_prompt(prompt)

                except (ValueError, LocalLLMError) as exc:

                    print(f"Error: {exc}")

        return 0

    except KeyboardInterrupt:

        print("\nGeneration interrupted.")

        return 130

    except (ValueError, LocalLLMError) as exc:

        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    raise SystemExit(main())
