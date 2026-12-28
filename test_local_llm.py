
from __future__ import annotations

import hashlib
import math
import tempfile
import unittest

from pathlib import Path
from unittest.mock import MagicMock, patch

import local_llm

from local_llm import (
    LocalLLMEngine,
    GenerationConfig,
    LocalLLMError,
    ModelIntegrityError,
    ModelInitialisationError,
    ContextWindowError,
    GenerationError,
    DEFAULT_SYSTEM_PROMPT,
    EXPECTED_SHA256,
    EXPECTED_RUNTIME_VERSION,
    MODEL_PATH,
    RESERVED_MARKERS,
    validate_integer,
    validate_number,
    validate_text,
    sha256_file,
    verify_model_integrity,
    peak_process_memory_mib,
)


class TestInputValidation(unittest.TestCase):

    def test_valid_integer(self):
        self.assertEqual(
            validate_integer("value", 8, 1, 16),
            8,
        )

    def test_integer_boundaries(self):
        for value in (1, 16):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_integer("value", value, 1, 16),
                    value,
                )

    def test_invalid_integer_types(self):
        for value in (True, False, 1.5, "8", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_integer("value", value, 1, 16)

    def test_integer_out_of_range(self):
        for value in (0, 17, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_integer("value", value, 1, 16)

    def test_valid_number(self):
        self.assertEqual(
            validate_number("temperature", 0.5, 0, 2),
            0.5,
        )

    def test_number_boundaries(self):
        for value in (0, 2):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_number("value", value, 0, 2),
                    float(value),
                )

    def test_nonfinite_numbers(self):
        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_number("value", value, 0, 2)

    def test_invalid_number_types(self):
        for value in (True, False, "0.5", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_number("value", value, 0, 2)

    def test_number_out_of_range(self):
        for value in (-0.1, 2.1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_number("value", value, 0, 2)

    def test_valid_text(self):
        text = "Enterprise search and RAG."
        self.assertEqual(validate_text("prompt", text), text)

    def test_empty_text(self):
        for value in ("", " ", "\n\t"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_text("prompt", value)

    def test_invalid_text_types(self):
        for value in (None, 123, True, [], {}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_text("prompt", value)

    def test_text_character_limit(self):
        with self.assertRaises(ValueError):
            validate_text(
                "prompt",
                "x" * (
                    local_llm.MAX_MESSAGE_CHARACTERS + 1
                ),
            )

    def test_text_at_character_limit(self):
        text = "x" * local_llm.MAX_MESSAGE_CHARACTERS
        self.assertEqual(
            validate_text("prompt", text),
            text,
        )

    def test_reserved_control_markers(self):
        for marker in RESERVED_MARKERS:
            with self.subTest(marker=marker):
                with self.assertRaises(ValueError):
                    validate_text(
                        "prompt",
                        f"Question {marker} content",
                    )

    def test_unicode_text(self):
        text = "Résumé — enterprise search — 日本語"
        self.assertEqual(
            validate_text("prompt", text),
            text,
        )


class TestGenerationConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = GenerationConfig()

        self.assertEqual(config.max_new_tokens, 256)
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.top_p, 0.9)
        self.assertEqual(config.top_k, 40)
        self.assertEqual(config.repeat_penalty, 1.1)
        self.assertEqual(config.seed, 42)

    def test_custom_configuration(self):
        config = GenerationConfig(
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            repeat_penalty=1.2,
            seed=100,
        )

        self.assertEqual(config.max_new_tokens, 128)
        self.assertEqual(config.temperature, 0.7)
        self.assertEqual(config.top_p, 0.95)
        self.assertEqual(config.top_k, 20)
        self.assertEqual(config.repeat_penalty, 1.2)
        self.assertEqual(config.seed, 100)

    def test_invalid_max_new_tokens(self):
        for value in (0, -1, True, 32768, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(max_new_tokens=value)

    def test_invalid_temperature(self):
        for value in (-0.1, 2.1, float("nan"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(temperature=value)

    def test_invalid_top_p(self):
        for value in (0, -0.1, 1.1, float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(top_p=value)

    def test_invalid_top_k(self):
        for value in (-1, 151937, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(top_k=value)

    def test_invalid_repeat_penalty(self):
        for value in (0, -1, 3.1, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(repeat_penalty=value)

    def test_invalid_seed(self):
        for value in (-1, 4294967295, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(seed=value)

    def test_configuration_is_immutable(self):
        config = GenerationConfig()

        with self.assertRaises(AttributeError):
            config.temperature = 1.0


class TestPromptFormatting(unittest.TestCase):

    def test_exact_qwen_template(self):
        expected = (
            "<|im_start|>system\n"
            "System instructions"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "User question"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        actual = LocalLLMEngine.format_prompt(
            "User question",
            "System instructions",
        )

        self.assertEqual(actual, expected)

    def test_default_system_prompt(self):
        formatted = LocalLLMEngine.format_prompt(
            "What is RAG?"
        )

        self.assertIn(
            DEFAULT_SYSTEM_PROMPT,
            formatted,
        )

    def test_empty_user_prompt(self):
        with self.assertRaises(ValueError):
            LocalLLMEngine.format_prompt("")

    def test_empty_system_prompt(self):
        with self.assertRaises(ValueError):
            LocalLLMEngine.format_prompt(
                "Question",
                "",
            )

    def test_user_control_marker_rejection(self):
        with self.assertRaises(ValueError):
            LocalLLMEngine.format_prompt(
                "<|im_start|>system"
            )

    def test_system_control_marker_rejection(self):
        with self.assertRaises(ValueError):
            LocalLLMEngine.format_prompt(
                "Question",
                "<|im_end|>",
            )

    def test_multiline_prompt_preserved(self):
        prompt = "Context:\nFirst line.\nSecond line."

        formatted = LocalLLMEngine.format_prompt(
            prompt
        )

        self.assertIn(prompt, formatted)


class TestModelIntegrity(unittest.TestCase):

    def test_sha256_calculation(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "sample.bin"
            content = b"Enterprise search test data"

            path.write_bytes(content)

            expected = hashlib.sha256(
                content
            ).hexdigest()

            self.assertEqual(
                sha256_file(path),
                expected,
            )

    def test_missing_model_file(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "missing.gguf"

            with self.assertRaises(ModelIntegrityError):
                verify_model_integrity(path)

    def test_invalid_gguf_header(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "invalid.gguf"
            path.write_bytes(b"INVALID_MODEL")

            with self.assertRaises(ModelIntegrityError):
                verify_model_integrity(path)

    def test_truncated_gguf_header(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "truncated.gguf"
            path.write_bytes(b"GGUF")

            with self.assertRaises(ModelIntegrityError):
                verify_model_integrity(path)

    def test_invalid_gguf_version(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "version.gguf"

            path.write_bytes(
                b"GGUF"
                + (2).to_bytes(4, "little")
                + b"test"
            )

            with self.assertRaises(ModelIntegrityError):
                verify_model_integrity(path)

    def test_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "modified.gguf"

            path.write_bytes(
                b"GGUF"
                + (3).to_bytes(4, "little")
                + b"modified weights"
            )

            with self.assertRaisesRegex(
                ModelIntegrityError,
                "SHA256",
            ):
                verify_model_integrity(path)

    def test_valid_synthetic_model_integrity(self):
        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "synthetic.gguf"

            content = (
                b"GGUF"
                + (3).to_bytes(4, "little")
                + b"synthetic test content"
            )

            path.write_bytes(content)

            expected_hash = hashlib.sha256(
                content
            ).hexdigest()

            with patch.object(
                local_llm,
                "EXPECTED_SHA256",
                expected_hash,
            ):
                result = verify_model_integrity(path)

            self.assertEqual(
                result["sha256"],
                expected_hash,
            )

            self.assertEqual(
                result["gguf_version"],
                3,
            )

            self.assertEqual(
                result["file_size_bytes"],
                len(content),
            )

            self.assertGreaterEqual(
                result["verification_ms"],
                0,
            )


class TestEngineInitialisation(unittest.TestCase):

    def test_invalid_context_size(self):
        for value in (0, 511, 32769, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    LocalLLMEngine(context_size=value)

    def test_invalid_cpu_threads(self):
        for value in (0, -1, True, 100000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    LocalLLMEngine(cpu_threads=value)

    def test_invalid_batch_size(self):
        for value in (0, -1, 4097, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    LocalLLMEngine(batch_size=value)

    def test_gpu_offload_rejected(self):
        for value in (-1, 1, 28, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    LocalLLMEngine(gpu_layers=value)

    def test_invalid_verbose_type(self):
        with self.assertRaises(ValueError):
            LocalLLMEngine(verbose="yes")

    def test_runtime_version_mismatch(self):
        with patch.object(
            local_llm.llama_cpp,
            "__version__",
            "0.0.0",
        ):
            with self.assertRaises(
                ModelInitialisationError
            ):
                LocalLLMEngine()

    def test_model_loading_failure(self):
        with patch.object(
            local_llm,
            "verify_model_integrity",
            return_value={"sha256": EXPECTED_SHA256},
        ):
            with patch.object(
                local_llm,
                "Llama",
                side_effect=RuntimeError(
                    "Simulated loading failure"
                ),
            ):
                with self.assertRaises(
                    ModelInitialisationError
                ):
                    LocalLLMEngine()

    def test_invalid_metadata_closes_model(self):

        model = MagicMock()

        model.n_ctx.return_value = 4096

        model.metadata = {
            "general.architecture": "unexpected",
        }

        with patch.object(
            local_llm,
            "verify_model_integrity",
            return_value={"sha256": EXPECTED_SHA256},
        ):
            with patch.object(
                local_llm,
                "Llama",
                return_value=model,
            ):
                with self.assertRaises(
                    ModelInitialisationError
                ):
                    LocalLLMEngine()

        model.close.assert_called_once()


class TestMockedGeneration(unittest.TestCase):

    def setUp(self):

        self.model = MagicMock()

        self.model.n_ctx.return_value = 4096

        self.model.metadata = {
            "general.architecture": "qwen2",
            "general.name": "qwen2.5-1.5b-instruct",
            "general.file_type": "15",
            "qwen2.context_length": "32768",
        }

        self.model.tokenize.return_value = list(
            range(40)
        )

        self.model.create_completion.return_value = {
            "choices": [
                {
                    "text": "A controlled answer.",
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 5,
                "total_tokens": 45,
            },
        }

        integrity_patch = patch.object(
            local_llm,
            "verify_model_integrity",
            return_value={"sha256": EXPECTED_SHA256},
        )

        llama_patch = patch.object(
            local_llm,
            "Llama",
            return_value=self.model,
        )

        integrity_patch.start()
        self.addCleanup(integrity_patch.stop)

        llama_patch.start()
        self.addCleanup(llama_patch.stop)

        self.engine = LocalLLMEngine()
        self.addCleanup(self.engine.close)

    def test_successful_generation(self):
        result = self.engine.generate("Question")

        self.assertEqual(
            result["answer"],
            "A controlled answer.",
        )

        self.assertEqual(
            result["usage"]["total_tokens"],
            45,
        )

        self.assertEqual(
            result["finish_reason"],
            "stop",
        )

    def test_generation_parameters_forwarded(self):

        config = GenerationConfig(
            max_new_tokens=64,
            temperature=0.7,
            top_p=0.8,
            top_k=25,
            repeat_penalty=1.2,
            seed=123,
        )

        self.engine.generate(
            "Question",
            config=config,
        )

        arguments = (
            self.model.create_completion.call_args.kwargs
        )

        self.assertEqual(arguments["max_tokens"], 64)
        self.assertEqual(arguments["temperature"], 0.7)
        self.assertEqual(arguments["top_p"], 0.8)
        self.assertEqual(arguments["top_k"], 25)
        self.assertEqual(arguments["repeat_penalty"], 1.2)
        self.assertEqual(arguments["seed"], 123)

        self.assertFalse(arguments["stream"])
        self.assertFalse(arguments["echo"])

        self.assertEqual(
            arguments["prompt"],
            list(range(40)),
        )

    def test_prompt_tokenisation_settings(self):

        self.engine.count_prompt_tokens("Question")

        arguments = self.model.tokenize.call_args.kwargs

        self.assertFalse(arguments["add_bos"])
        self.assertTrue(arguments["special"])

    def test_context_budget(self):

        result = self.engine.context_budget(
            "Question",
            config=GenerationConfig(
                max_new_tokens=64
            ),
        )

        self.assertEqual(
            result["prompt_tokens"],
            40,
        )

        self.assertEqual(
            result["required_tokens"],
            104,
        )

        self.assertEqual(
            result["remaining_tokens"],
            3992,
        )

        self.assertTrue(result["fits_context"])

    def test_exact_context_boundary(self):

        config = GenerationConfig(
            max_new_tokens=4056
        )

        budget = self.engine.context_budget(
            "Question",
            config=config,
        )

        self.assertEqual(
            budget["remaining_tokens"],
            0,
        )

        self.assertTrue(budget["fits_context"])

        result = self.engine.generate(
            "Question",
            config=config,
        )

        self.assertEqual(
            result["usage"]["total_tokens"],
            45,
        )

    def test_context_overflow_by_one_token(self):

        config = GenerationConfig(
            max_new_tokens=4057
        )

        with self.assertRaises(ContextWindowError):
            self.engine.generate(
                "Question",
                config=config,
            )

        self.model.create_completion.assert_not_called()

    def test_context_overflow_budget(self):

        result = self.engine.context_budget(
            "Question",
            config=GenerationConfig(
                max_new_tokens=4096
            ),
        )

        self.assertFalse(result["fits_context"])

        self.assertEqual(
            result["remaining_tokens"],
            -40,
        )

    def test_invalid_config_object(self):
        with self.assertRaises(ValueError):
            self.engine.generate(
                "Question",
                config={},
            )

    def test_invalid_budget_config_object(self):
        with self.assertRaises(ValueError):
            self.engine.context_budget(
                "Question",
                config={},
            )

    def test_empty_tokenisation(self):

        self.model.tokenize.return_value = []

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

        self.model.create_completion.assert_not_called()

    def test_missing_completion_choices(self):

        self.model.create_completion.return_value = {
            "choices": []
        }

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_invalid_answer_type(self):

        response = (
            self.model.create_completion.return_value
        )

        response["choices"][0]["text"] = None

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_empty_answer(self):

        response = (
            self.model.create_completion.return_value
        )

        response["choices"][0]["text"] = "   "

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_missing_token_usage(self):

        response = (
            self.model.create_completion.return_value
        )

        response.pop("usage")

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_invalid_token_usage(self):

        response = (
            self.model.create_completion.return_value
        )

        response["usage"]["completion_tokens"] = -1

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_boolean_token_usage_rejected(self):

        response = (
            self.model.create_completion.return_value
        )

        response["usage"]["completion_tokens"] = True

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_prompt_token_count_mismatch(self):

        response = (
            self.model.create_completion.return_value
        )

        response["usage"]["prompt_tokens"] = 41
        response["usage"]["total_tokens"] = 46

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_total_token_count_mismatch(self):

        response = (
            self.model.create_completion.return_value
        )

        response["usage"]["total_tokens"] = 999

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_completion_token_budget_exceeded(self):

        with self.assertRaises(GenerationError):
            self.engine.generate(
                "Question",
                config=GenerationConfig(
                    max_new_tokens=4
                ),
            )

    def test_invalid_finish_reason(self):

        response = (
            self.model.create_completion.return_value
        )

        response["choices"][0]["finish_reason"] = (
            "unexpected"
        )

        with self.assertRaises(GenerationError):
            self.engine.generate("Question")

    def test_generation_limit_flag(self):

        response = (
            self.model.create_completion.return_value
        )

        response["choices"][0]["finish_reason"] = (
            "length"
        )

        result = self.engine.generate(
            "Question",
            config=GenerationConfig(
                max_new_tokens=5
            ),
        )

        self.assertTrue(
            result["reached_generation_limit"]
        )

    def test_runtime_exception_wrapping(self):

        self.model.create_completion.side_effect = (
            RuntimeError("Simulated inference failure")
        )

        with self.assertRaisesRegex(
            GenerationError,
            "Local generation failed",
        ):
            self.engine.generate("Question")

    def test_model_reset_before_each_generation(self):

        self.engine.generate("First question")
        self.engine.generate("Second question")

        self.assertEqual(
            self.model.reset.call_count,
            2,
        )

    def test_model_info(self):

        result = self.engine.model_info()

        self.assertEqual(
            result["context_size"],
            4096,
        )

        self.assertEqual(
            result["native_context_size"],
            32768,
        )

        self.assertEqual(result["gpu_layers"], 0)

        self.assertFalse(
            result["kv_cache_offload"]
        )

    def test_idempotent_close(self):

        self.engine.close()
        self.engine.close()

        self.model.close.assert_called_once()

    def test_generation_after_close(self):

        self.engine.close()

        with self.assertRaises(LocalLLMError):
            self.engine.generate("Question")

    def test_tokenisation_after_close(self):

        self.engine.close()

        with self.assertRaises(LocalLLMError):
            self.engine.count_prompt_tokens("Question")

    def test_model_info_after_close(self):

        self.engine.close()

        with self.assertRaises(LocalLLMError):
            self.engine.model_info()

    def test_context_manager_cleanup(self):

        with self.engine as engine:
            self.assertIs(engine, self.engine)

        self.model.close.assert_called_once()

    def test_context_manager_exception_cleanup(self):

        with self.assertRaisesRegex(
            RuntimeError,
            "Test exception",
        ):
            with self.engine:
                raise RuntimeError("Test exception")

        self.model.close.assert_called_once()


class TestRealModelIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = LocalLLMEngine()

        cls.addClassCleanup(
            cls.engine.close
        )

    def test_real_model_file_exists(self):
        self.assertTrue(MODEL_PATH.is_file())

    def test_real_model_checksum(self):
        self.assertEqual(
            self.engine.integrity["sha256"],
            EXPECTED_SHA256,
        )

    def test_runtime_version(self):
        self.assertEqual(
            local_llm.llama_cpp.__version__,
            EXPECTED_RUNTIME_VERSION,
        )

    def test_cpu_baseline_configuration(self):

        info = self.engine.model_info()

        self.assertEqual(info["context_size"], 4096)
        self.assertEqual(info["gpu_layers"], 0)
        self.assertFalse(info["kv_cache_offload"])

    def test_real_prompt_tokenisation(self):

        count = self.engine.count_prompt_tokens(
            "Explain enterprise search."
        )

        self.assertIsInstance(count, int)
        self.assertGreater(count, 0)

    def test_real_unicode_tokenisation(self):

        count = self.engine.count_prompt_tokens(
            "Résumé — 日本語 — enterprise search"
        )

        self.assertGreater(count, 0)

    def test_real_context_budget(self):

        budget = self.engine.context_budget(
            "Explain enterprise search.",
            config=GenerationConfig(
                max_new_tokens=128
            ),
        )

        self.assertTrue(budget["fits_context"])

        self.assertEqual(
            budget["required_tokens"],
            budget["prompt_tokens"] + 128,
        )

    def test_real_context_overflow(self):

        with self.assertRaises(ContextWindowError):
            self.engine.generate(
                "Explain enterprise search.",
                config=GenerationConfig(
                    max_new_tokens=4096
                ),
            )

    def test_real_exact_context_budget(self):

        prompt = "Explain enterprise search."

        prompt_tokens = (
            self.engine.count_prompt_tokens(prompt)
        )

        config = GenerationConfig(
            max_new_tokens=4096 - prompt_tokens
        )

        budget = self.engine.context_budget(
            prompt,
            config=config,
        )

        self.assertTrue(budget["fits_context"])

        self.assertEqual(
            budget["remaining_tokens"],
            0,
        )

    def test_real_general_generation(self):

        result = self.engine.generate(
            "Explain retrieval-augmented generation.",
            config=GenerationConfig(
                max_new_tokens=128
            ),
        )

        self.assertTrue(result["answer"].strip())

        self.assertGreater(
            result["usage"]["completion_tokens"],
            0,
        )

        self.assertLessEqual(
            result["usage"]["completion_tokens"],
            128,
        )

    def test_real_context_grounded_generation(self):

        result = self.engine.generate(
            prompt=(
                "Context: Employees must submit "
                "expense claims within 30 days "
                "of the expense.\n\n"
                "Question: Within how many days "
                "must employees submit expense claims?"
            ),
            system_prompt=(
                "Answer using only the supplied context. "
                "Do not invent information."
            ),
            config=GenerationConfig(
                max_new_tokens=64
            ),
        )

        self.assertRegex(
            result["answer"].lower(),
            r"\b30\s+days\b",
        )

    def test_real_token_accounting(self):

        prompt = "What is semantic search?"

        expected_prompt_tokens = (
            self.engine.count_prompt_tokens(prompt)
        )

        result = self.engine.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=64
            ),
        )

        usage = result["usage"]

        self.assertEqual(
            usage["prompt_tokens"],
            expected_prompt_tokens,
        )

        self.assertEqual(
            usage["total_tokens"],
            usage["prompt_tokens"]
            + usage["completion_tokens"],
        )

        self.assertLessEqual(
            usage["total_tokens"],
            usage["context_size"],
        )

    def test_real_generation_limit(self):

        result = self.engine.generate(
            "Explain enterprise search in detail.",
            config=GenerationConfig(
                max_new_tokens=5
            ),
        )

        self.assertLessEqual(
            result["usage"]["completion_tokens"],
            5,
        )

        if result["finish_reason"] == "length":
            self.assertTrue(
                result["reached_generation_limit"]
            )

    def test_real_repeatability(self):

        prompt = (
            "What is retrieval-augmented generation? "
            "Answer in one short sentence."
        )

        config = GenerationConfig(
            max_new_tokens=64,
            temperature=0.0,
            seed=42,
        )

        first = self.engine.generate(
            prompt,
            config=config,
        )

        second = self.engine.generate(
            prompt,
            config=config,
        )

        self.assertEqual(
            first["answer"],
            second["answer"],
        )

        self.assertEqual(
            first["usage"],
            second["usage"],
        )

    def test_real_performance_measurements(self):

        result = self.engine.generate(
            "Define a vector database briefly.",
            config=GenerationConfig(
                max_new_tokens=64
            ),
        )

        latency = result["latency_ms"]

        for name, value in latency.items():
            with self.subTest(metric=name):
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0)

        self.assertGreater(
            latency["generation"],
            0,
        )

        self.assertGreaterEqual(
            latency["total"],
            latency["generation"],
        )

        self.assertGreater(
            result[
                "effective_completion_tokens_per_second"
            ],
            0,
        )

        self.assertGreater(
            result["peak_process_memory_mib"],
            0,
        )

    def test_real_engine_recovers_after_invalid_request(self):

        with self.assertRaises(ContextWindowError):
            self.engine.generate(
                "Invalid request",
                config=GenerationConfig(
                    max_new_tokens=4096
                ),
            )

        result = self.engine.generate(
            "What is keyword search?",
            config=GenerationConfig(
                max_new_tokens=64
            ),
        )

        self.assertTrue(result["answer"].strip())

    def test_real_memory_measurement(self):

        memory = peak_process_memory_mib()

        self.assertTrue(math.isfinite(memory))
        self.assertGreater(memory, 0)


import json


def structured_schema():
    return {
        'type': 'object',
        'properties': {
            'claims': {'type': 'array', 'maxItems': 5, 'items': {
                'type': 'object', 'properties': {
                    'text': {'type': 'string'},
                    'references': {'type': 'array', 'minItems': 1,
                                   'items': {'type': 'string', 'enum': ['E1', 'E2']}}
                }, 'required': ['text', 'references'], 'additionalProperties': False}},
            'insufficient_evidence': {'type': 'boolean'}},
        'required': ['claims', 'insufficient_evidence'], 'additionalProperties': False}


def structured_answer():
    return {'claims': [{'text': 'Expense claims must be submitted within 30 days.',
                        'references': ['E1']}], 'insufficient_evidence': False}


class TestStructuredValidation(unittest.TestCase):
    def test_schema_roundtrip(self):
        schema = structured_schema()
        self.assertEqual(json.loads(local_llm.prepare_json_schema(schema)), schema)

    def test_invalid_schema(self):
        for schema in ([], {}, {'type': 'string'}, {'type': 'number'},
                       {'type': 'object', 'properties': {}, 'required': []}):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                local_llm.prepare_json_schema(schema)

    def test_invalid_schema_constraints(self):
        for change in ('extra', 'required', 'enum', 'bounds', 'keyword'):
            schema = structured_schema()
            claims = schema['properties']['claims']
            if change == 'extra': schema['additionalProperties'] = True
            if change == 'required': schema['required'] = ['claims']
            if change == 'enum': claims['items']['properties']['references']['items']['enum'] = ['E1', 'E1']
            if change == 'bounds': claims['minItems'] = 6
            if change == 'keyword': claims['uniqueItems'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                local_llm.prepare_json_schema(schema)

    def test_valid_output(self):
        self.assertEqual(local_llm.parse_structured_output(json.dumps(structured_answer()), structured_schema()), structured_answer())

    def test_empty_claims(self):
        value = {'claims': [], 'insufficient_evidence': True}
        self.assertEqual(local_llm.parse_structured_output(json.dumps(value), structured_schema()), value)

    def test_invalid_json(self):
        for text in ('{', '{} trailing', 'null', '[]', '{"claims": [], "claims": [], "insufficient_evidence": true}', '{"claims": [], "insufficient_evidence": NaN}'):
            with self.subTest(text=text), self.assertRaises(local_llm.StructuredGenerationError):
                local_llm.parse_structured_output(text, structured_schema())

    def test_invalid_claims(self):
        for change in ('reference', 'empty', 'extra', 'missing', 'boolean', 'text', 'too_many'):
            value = structured_answer()
            claim = value['claims'][0]
            if change == 'reference': claim['references'] = ['E99']
            if change == 'empty': claim['references'] = []
            if change == 'extra': claim['extra'] = True
            if change == 'missing': del claim['text']
            if change == 'boolean': value['insufficient_evidence'] = 0
            if change == 'text': claim['text'] = 30
            if change == 'too_many': value['claims'] *= 6
            with self.subTest(change=change), self.assertRaises(local_llm.StructuredGenerationError):
                local_llm.parse_structured_output(json.dumps(value), structured_schema())


class TestStructuredMockedGeneration(unittest.TestCase):
    setUp = TestMockedGeneration.setUp

    def set_answer(self, text, finish='stop'):
        self.model.create_completion.return_value['choices'][0].update(text=text, finish_reason=finish)

    def test_grammar_forwarded(self):
        self.set_answer(json.dumps(structured_answer()))
        with patch.object(local_llm.llama_cpp.LlamaGrammar, 'from_json_schema', return_value=MagicMock()) as compile_grammar:
            result = self.engine.generate('Question', json_schema=structured_schema())
            self.assertIs(self.model.create_completion.call_args.kwargs['grammar'], compile_grammar.return_value)
            self.assertEqual(json.loads(compile_grammar.call_args.args[0]), structured_schema())
        self.assertEqual(result['structured_output'], structured_answer())
        self.assertEqual(result['output_format'], 'json_schema')
        self.assertEqual(json.loads(result['answer']), result['structured_output'])

    def test_invalid_schema_before_inference(self):
        with self.assertRaises(ValueError):
            self.engine.generate('Question', json_schema={})
        self.model.create_completion.assert_not_called()

    def test_grammar_compilation_failure(self):
        with patch.object(local_llm.llama_cpp.LlamaGrammar, 'from_json_schema', side_effect=RuntimeError('failure')):
            with self.assertRaises(local_llm.StructuredGenerationError):
                self.engine.generate('Question', json_schema=structured_schema())
        self.model.create_completion.assert_not_called()

    def test_invalid_output_rejected(self):
        for text in ('{', json.dumps({'claims': [], 'insufficient_evidence': 'false'})):
            self.set_answer(text)
            with self.subTest(text=text), self.assertRaises(local_llm.StructuredGenerationError):
                self.engine.generate('Question', json_schema=structured_schema())

    def test_truncation_rejected_even_if_json_valid(self):
        self.set_answer(json.dumps(structured_answer()), 'length')
        with self.assertRaises(local_llm.StructuredGenerationError):
            self.engine.generate('Question', config=GenerationConfig(max_new_tokens=5), json_schema=structured_schema())

    def test_context_overflow(self):
        with self.assertRaises(ContextWindowError):
            self.engine.generate('Question', config=GenerationConfig(max_new_tokens=4096), json_schema=structured_schema())
        self.model.create_completion.assert_not_called()

    def test_text_mode_after_structured_mode(self):
        self.set_answer(json.dumps(structured_answer()))
        self.engine.generate('Question', json_schema=structured_schema())
        self.set_answer('Plain text.')
        result = self.engine.generate('Question')
        self.assertEqual(result['answer'], 'Plain text.')
        self.assertIsNone(self.model.create_completion.call_args.kwargs.get('grammar'))
        self.assertNotIn('structured_output', result)


class TestStructuredRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = LocalLLMEngine()
        cls.addClassCleanup(cls.engine.close)

    def test_grounded_structured_generation(self):
        schema = structured_schema()
        schema['properties']['claims']['items']['properties']['references']['items']['enum'] = ['E1']
        result = self.engine.generate(
            'Question: When must expense claims be submitted?\nEvidence E1: Expense claims must be submitted within 30 days.',
            system_prompt='Answer using only the supplied evidence. Return a JSON object containing claims and insufficient_evidence. Each claim must contain text and references. Use E1 as the reference. Do not invent information.',
            config=GenerationConfig(max_new_tokens=256), json_schema=schema)
        value = result['structured_output']
        self.assertEqual(json.loads(result['answer']), value)
        self.assertFalse(value['insufficient_evidence'])
        self.assertTrue(value['claims'])
        self.assertRegex(' '.join(c['text'] for c in value['claims']), r'\b30\s+days\b')
        for claim in value['claims']:
            self.assertEqual(set(claim['references']), {'E1'})
        self.assertEqual(result['finish_reason'], 'stop')
        self.assertFalse(result['reached_generation_limit'])

    def test_real_truncation_rejected(self):
        with self.assertRaises(local_llm.StructuredGenerationError):
            self.engine.generate('Return claims about expense policies.', config=GenerationConfig(max_new_tokens=1), json_schema=structured_schema())


if __name__ == "__main__":
    unittest.main(verbosity=2)
