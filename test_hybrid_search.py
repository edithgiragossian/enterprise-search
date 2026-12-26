
import hashlib
import json
import math
import subprocess
import sys
import unittest

from pathlib import Path
from unittest.mock import patch

import hybrid_search as pipeline

from hybrid_search import (
    HybridSearchEngine,
    HybridRetrievalError,
    reciprocal_rank_score,
    fuse_rankings,
)

from keyword_search import (
    INDEX_PATH,
    SOURCE_FILE,
)


PROJECT_DIR = Path(__file__).resolve().parent

TEST_QUERY = "model deployment requirements"


def make_result(
    chunk_id,
    rank,
    score=1.0,
):
    return {
        "rank": rank,
        "score": score,
        "chunk_id": chunk_id,
        "document_id": f"document_{chunk_id}",
        "title": f"Title {chunk_id}",
        "source": "test",
        "file_path": f"{chunk_id}.txt",
        "document_types": ["prd"],
        "chunk_index": 0,
        "character_start": 0,
        "character_end": 4,
        "text": "test",
    }


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


class TestReciprocalRank(unittest.TestCase):

    def test_rank_one(self):
        self.assertAlmostEqual(
            reciprocal_rank_score(1, 60),
            1 / 61,
            places=14,
        )

    def test_rank_decay(self):
        self.assertGreater(
            reciprocal_rank_score(1),
            reciprocal_rank_score(10),
        )

    def test_weighted_score(self):
        self.assertAlmostEqual(
            reciprocal_rank_score(
                5,
                rrf_k=60,
                weight=2.0,
            ),
            2 / 65,
            places=14,
        )

    def test_invalid_rank(self):
        for value in (
            0, -1, True, 1.5, None,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    reciprocal_rank_score(value)

    def test_invalid_smoothing_constant(self):
        for value in (
            0, -1, True, 1.5, None,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    reciprocal_rank_score(
                        1,
                        rrf_k=value,
                    )

    def test_invalid_weights(self):
        for value in (
            0, -1, True, None,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    reciprocal_rank_score(
                        1,
                        weight=value,
                    )


class TestFusion(unittest.TestCase):

    def setUp(self):
        self.semantic = [
            make_result("A", 1, 0.85),
            make_result("C", 2, 0.80),
            make_result("B", 3, 0.75),
        ]

        self.keyword = [
            make_result("B", 1, 12.0),
            make_result("D", 2, 10.0),
            make_result("A", 3, 8.0),
        ]

    def test_candidate_union(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        self.assertEqual(
            {result["chunk_id"] for result in fused},
            {"A", "B", "C", "D"},
        )

        self.assertEqual(len(fused), 4)

    def test_shared_candidate_score(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        result = next(
            item for item in fused
            if item["chunk_id"] == "A"
        )

        self.assertAlmostEqual(
            result["score"],
            1 / 61 + 1 / 63,
            places=14,
        )

    def test_single_engine_score(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        result = next(
            item for item in fused
            if item["chunk_id"] == "C"
        )

        self.assertAlmostEqual(
            result["score"],
            1 / 62,
            places=14,
        )

        self.assertIsNone(
            result["bm25_rank"]
        )

        self.assertIsNone(
            result["bm25_score"]
        )

    def test_deterministic_tie_breaking(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        self.assertEqual(
            [item["chunk_id"] for item in fused],
            ["A", "B", "C", "D"],
        )

    def test_original_scores_preserved(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        result = next(
            item for item in fused
            if item["chunk_id"] == "A"
        )

        self.assertEqual(
            result["semantic_score"],
            0.85,
        )

        self.assertEqual(
            result["bm25_score"],
            8.0,
        )

    def test_raw_scores_do_not_affect_fusion(self):
        baseline = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        for item in self.keyword:
            item["score"] *= 1000

        modified = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        self.assertEqual(
            [
                (item["chunk_id"], item["score"])
                for item in baseline
            ],
            [
                (item["chunk_id"], item["score"])
                for item in modified
            ],
        )

    def test_weight_changes_ranking(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
            semantic_weight=1.0,
            keyword_weight=3.0,
        )

        self.assertEqual(
            fused[0]["chunk_id"],
            "B",
        )

    def test_empty_rankings(self):
        self.assertEqual(
            fuse_rankings([], []),
            [],
        )

    def test_semantic_only(self):
        fused = fuse_rankings(
            self.semantic,
            [],
        )

        self.assertEqual(
            [item["chunk_id"] for item in fused],
            ["A", "C", "B"],
        )

        for item in fused:
            self.assertEqual(
                item["retrieved_by"],
                ["semantic"],
            )

    def test_keyword_only(self):
        fused = fuse_rankings(
            [],
            self.keyword,
        )

        self.assertEqual(
            [item["chunk_id"] for item in fused],
            ["B", "D", "A"],
        )

        for item in fused:
            self.assertEqual(
                item["retrieved_by"],
                ["bm25"],
            )

    def test_duplicate_candidate_rejected(self):
        duplicate = [
            make_result("A", 1),
            make_result("A", 2),
        ]

        with self.assertRaises(ValueError):
            fuse_rankings(duplicate, [])

    def test_invalid_rank_sequence(self):
        invalid = [
            make_result("A", 1),
            make_result("B", 3),
        ]

        with self.assertRaises(ValueError):
            fuse_rankings(invalid, [])

    def test_nonfinite_score_rejected(self):
        invalid = [
            make_result(
                "A",
                1,
                float("nan"),
            )
        ]

        with self.assertRaises(ValueError):
            fuse_rankings(invalid, [])

    def test_missing_payload_rejected(self):
        invalid = make_result("A", 1)

        del invalid["text"]

        with self.assertRaises(ValueError):
            fuse_rankings([invalid], [])

    def test_conflicting_payload_rejected(self):
        first = make_result("A", 1)
        second = make_result("A", 1)

        second["text"] = "conflicting evidence"

        with self.assertRaises(ValueError):
            fuse_rankings(
                [first],
                [second],
            )

    def test_provenance_tracking(self):
        fused = fuse_rankings(
            self.semantic,
            self.keyword,
        )

        shared = next(
            item for item in fused
            if item["chunk_id"] == "A"
        )

        self.assertEqual(
            shared["retrieved_by"],
            ["semantic", "bm25"],
        )

        self.assertEqual(
            shared["retriever_count"],
            2,
        )

    def test_input_results_not_modified(self):
        original = json.dumps(
            self.semantic,
            sort_keys=True,
        )

        fuse_rankings(
            self.semantic,
            self.keyword,
        )

        self.assertEqual(
            original,
            json.dumps(
                self.semantic,
                sort_keys=True,
            ),
        )

    def test_reference_formula_equivalence(self):
        k = 60
        semantic_weight = 1.5
        keyword_weight = 0.8

        semantic_ranks = {
            item["chunk_id"]: item["rank"]
            for item in self.semantic
        }

        keyword_ranks = {
            item["chunk_id"]: item["rank"]
            for item in self.keyword
        }

        expected = {}

        for chunk_id in (
            semantic_ranks.keys()
            | keyword_ranks.keys()
        ):
            score = 0.0

            if chunk_id in semantic_ranks:
                score += (
                    semantic_weight
                    / (k + semantic_ranks[chunk_id])
                )

            if chunk_id in keyword_ranks:
                score += (
                    keyword_weight
                    / (k + keyword_ranks[chunk_id])
                )

            expected[chunk_id] = score

        actual = fuse_rankings(
            self.semantic,
            self.keyword,
            rrf_k=k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        expected_order = sorted(
            expected,
            key=lambda chunk_id: (
                -expected[chunk_id],
                chunk_id,
            ),
        )

        self.assertEqual(
            [item["chunk_id"] for item in actual],
            expected_order,
        )

        for item in actual:
            self.assertAlmostEqual(
                item["score"],
                expected[item["chunk_id"]],
                places=14,
            )


class TestHybridIntegration(unittest.TestCase):


    def assert_equivalent_results(
        self,
        actual,
        expected,
    ):
        self.assertEqual(
            len(actual),
            len(expected),
        )

        for actual_item, expected_item in zip(
            actual,
            expected,
        ):
            with self.subTest(
                rank=expected_item["rank"],
                chunk_id=expected_item["chunk_id"],
            ):
                self.assertEqual(
                    actual_item.keys(),
                    expected_item.keys(),
                )

                for field in expected_item:
                    actual_value = actual_item[field]
                    expected_value = expected_item[field]

                    if field == "semantic_score":
                        if expected_value is None:
                            self.assertIsNone(
                                actual_value
                            )
                        else:
                            self.assertIsNotNone(
                                actual_value
                            )

                            self.assertTrue(
                                math.isfinite(actual_value)
                            )

                            self.assertTrue(
                                math.isclose(
                                    actual_value,
                                    expected_value,
                                    rel_tol=1e-7,
                                    abs_tol=1e-8,
                                ),
                                (
                                    "Semantic score mismatch: "
                                    f"{actual_value} != "
                                    f"{expected_value}"
                                ),
                            )

                    else:
                        self.assertEqual(
                            actual_value,
                            expected_value,
                            f"Mismatch in field: {field}",
                        )



    @classmethod
    def setUpClass(cls):
        cls.index_hash = sha256_file(INDEX_PATH)

        cls.records = {}

        with SOURCE_FILE.open(
            encoding="utf-8"
        ) as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)

                    cls.records[
                        record["chunk_id"]
                    ] = record

        cls.engine = HybridSearchEngine()

        cls.addClassCleanup(cls.engine.close)

        cls.baseline = cls.engine.search(
            TEST_QUERY,
            top_k=5,
        )

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

        if sha256_file(INDEX_PATH) != cls.index_hash:
            raise AssertionError(
                "BM25 index modified during tests."
            )

    def test_initialisation(self):
        self.assertFalse(self.engine.closed)

        self.assertIsNotNone(
            self.engine.semantic_engine
        )

        self.assertIsNotNone(
            self.engine.keyword_engine
        )

    def test_result_count(self):
        self.assertEqual(
            self.baseline["result_count"],
            5,
        )

        self.assertEqual(
            self.baseline["retrieval_strategy"],
            "hybrid_rrf",
        )

    def test_rank_sequence(self):
        self.assertEqual(
            [
                item["rank"]
                for item in self.baseline["results"]
            ],
            [1, 2, 3, 4, 5],
        )

    def test_score_order(self):
        scores = [
            item["score"]
            for item in self.baseline["results"]
        ]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True),
        )

        self.assertTrue(
            all(
                math.isfinite(score) and score > 0
                for score in scores
            )
        )

    def test_unique_chunks(self):
        results = self.baseline["results"]

        self.assertEqual(
            len({
                item["chunk_id"]
                for item in results
            }),
            len(results),
        )

    def test_candidate_accounting(self):
        stats = self.baseline[
            "candidate_statistics"
        ]

        self.assertEqual(
            stats["unique_candidates"],
            (
                stats["semantic_candidates"]
                + stats["bm25_candidates"]
                - stats["shared_candidates"]
            ),
        )

        self.assertEqual(
            stats["duplicates_removed"],
            stats["shared_candidates"],
        )

        self.assertEqual(
            stats["unique_candidates"],
            (
                stats["semantic_only_candidates"]
                + stats["bm25_only_candidates"]
                + stats["shared_candidates"]
            ),
        )

    def test_jaccard_similarity(self):
        stats = self.baseline[
            "candidate_statistics"
        ]

        expected = (
            stats["shared_candidates"]
            / stats["unique_candidates"]
        )

        self.assertAlmostEqual(
            stats["candidate_jaccard_similarity"],
            expected,
            places=14,
        )

    def test_source_payload_integrity(self):
        for item in self.baseline["results"]:
            source = self.records[
                item["chunk_id"]
            ]

            for field in (
                "document_id",
                "title",
                "source",
                "file_path",
                "text",
                "chunk_index",
                "character_start",
                "character_end",
            ):
                self.assertEqual(
                    item[field],
                    source[field],
                )

            self.assertEqual(
                item["document_types"],
                source["document_type_candidates"],
            )

    def test_score_reconstruction(self):
        for item in self.baseline["results"]:
            expected = 0.0

            if item["semantic_rank"] is not None:
                expected += (
                    1 / (60 + item["semantic_rank"])
                )

            if item["bm25_rank"] is not None:
                expected += (
                    1 / (60 + item["bm25_rank"])
                )

            self.assertAlmostEqual(
                item["score"],
                expected,
                places=14,
            )

    def test_document_type_filter(self):
        response = self.engine.search(
            TEST_QUERY,
            document_type="prd",
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for item in response["results"]:
            self.assertIn(
                "prd",
                item["document_types"],
            )

    def test_document_id_filter(self):
        document_id = self.baseline[
            "results"
        ][0]["document_id"]

        response = self.engine.search(
            TEST_QUERY,
            document_id=document_id,
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for item in response["results"]:
            self.assertEqual(
                item["document_id"],
                document_id,
            )

    def test_combined_filters(self):
        first = self.engine.search(
            TEST_QUERY,
            document_type="prd",
            top_k=1,
        )

        self.assertGreater(
            first["result_count"],
            0,
        )

        document_id = first[
            "results"
        ][0]["document_id"]

        response = self.engine.search(
            TEST_QUERY,
            document_type="prd",
            document_id=document_id,
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for item in response["results"]:
            self.assertIn(
                "prd",
                item["document_types"],
            )

            self.assertEqual(
                item["document_id"],
                document_id,
            )

    def test_nonexistent_document(self):
        response = self.engine.search(
            TEST_QUERY,
            document_id="nonexistent_document",
        )

        self.assertEqual(
            response["results"],
            [],
        )

        self.assertEqual(
            response["candidate_statistics"][
                "unique_candidates"
            ],
            0,
        )

    def test_semantic_only_fallback(self):
        response = self.engine.search(
            "zznonexistentkeywordxyz123"
        )

        stats = response["candidate_statistics"]

        self.assertEqual(
            stats["bm25_candidates"],
            0,
        )

        self.assertGreater(
            stats["semantic_candidates"],
            0,
        )

        for item in response["results"]:
            self.assertEqual(
                item["retrieved_by"],
                ["semantic"],
            )

    def test_invalid_queries(self):
        for query in (
            "", " ", None, 123, [],
            "a" * 10001,
        ):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    self.engine.search(query)

    def test_invalid_top_k(self):
        for value in (
            0, -1, True, 1.5, 41, 101,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.engine.search(
                        TEST_QUERY,
                        top_k=value,
                    )

    def test_invalid_filters(self):
        for field in (
            "document_type",
            "document_id",
        ):
            for value in (
                "", " ", 123, True, [],
            ):
                with self.subTest(
                    field=field,
                    value=value,
                ):
                    with self.assertRaises(ValueError):
                        self.engine.search(
                            TEST_QUERY,
                            **{field: value},
                        )

    def test_repeatability(self):
        response = self.engine.search(
            TEST_QUERY,
            top_k=5,
        )

        self.assert_equivalent_results(
            response["results"],
            self.baseline["results"],
        )

    def test_json_serialisation(self):
        encoded = json.dumps(
            self.baseline,
            allow_nan=False,
        )

        self.assertEqual(
            json.loads(encoded),
            self.baseline,
        )

    def test_latency_measurements(self):
        latency = self.baseline["latency_ms"]

        for value in latency.values():
            self.assertTrue(
                math.isfinite(value)
                and value >= 0
            )

        self.assertGreaterEqual(
            latency["total"],
            (
                latency["semantic_retrieval"]
                + latency["bm25_retrieval"]
                + latency["fusion"]
            ),
        )

    def test_semantic_failure_propagation(self):
        with patch.object(
            self.engine.semantic_engine,
            "search",
            side_effect=RuntimeError(
                "Simulated semantic failure"
            ),
        ):
            with self.assertRaises(
                HybridRetrievalError
            ):
                self.engine.search(TEST_QUERY)

    def test_keyword_failure_propagation(self):
        with patch.object(
            self.engine.keyword_engine,
            "search",
            side_effect=RuntimeError(
                "Simulated keyword failure"
            ),
        ):
            with self.assertRaises(
                HybridRetrievalError
            ):
                self.engine.search(TEST_QUERY)

    def test_engine_remains_usable_after_failure(self):
        with patch.object(
            self.engine.keyword_engine,
            "search",
            side_effect=RuntimeError(
                "Temporary failure"
            ),
        ):
            with self.assertRaises(
                HybridRetrievalError
            ):
                self.engine.search(TEST_QUERY)

        response = self.engine.search(
            TEST_QUERY
        )

        self.assert_equivalent_results(
            response["results"],
            self.baseline["results"],
        )


class TestHybridLifecycle(unittest.TestCase):

    def test_invalid_configuration(self):
        configurations = [
            {"rrf_k": 0},
            {"semantic_depth": 0},
            {"semantic_depth": 101},
            {"keyword_depth": 0},
            {"keyword_depth": 101},
            {"semantic_weight": 0},
            {"keyword_weight": -1},
            {"keyword_weight": float("nan")},
        ]

        for config in configurations:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    HybridSearchEngine(**config)

    def test_partial_initialisation_cleanup(self):
        with patch.object(
            pipeline,
            "SemanticSearchEngine",
        ) as semantic_class:

            context = semantic_class.return_value

            with patch.object(
                pipeline,
                "KeywordSearchEngine",
                side_effect=RuntimeError(
                    "Simulated startup failure"
                ),
            ):
                with self.assertRaises(RuntimeError):
                    HybridSearchEngine()

            context.__exit__.assert_called_once()

    def test_context_manager_cleanup(self):
        with patch.object(
            pipeline,
            "SemanticSearchEngine",
        ) as semantic_class:

            with patch.object(
                pipeline,
                "KeywordSearchEngine",
            ) as keyword_class:

                with HybridSearchEngine() as engine:
                    self.assertFalse(engine.closed)

                self.assertTrue(engine.closed)

                semantic_class.return_value.__exit__.assert_called_once()

                keyword_class.return_value.__exit__.assert_called_once()

                engine.close()

                with self.assertRaises(RuntimeError):
                    engine.search(TEST_QUERY)

    def test_cli_json_output(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(
                    PROJECT_DIR / "hybrid_search.py"
                ),
                "--query",
                TEST_QUERY,
                "--top-k",
                "3",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        response = json.loads(
            completed.stdout
        )

        self.assertEqual(
            response["retrieval_strategy"],
            "hybrid_rrf",
        )

        self.assertEqual(
            response["result_count"],
            3,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
