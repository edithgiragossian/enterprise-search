
import json
import math
import unittest
from pathlib import Path

from semantic_search import (
    SemanticSearchEngine,
    COLLECTION_NAME,
    MAX_TOP_K,
)


PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    PROJECT_DIR / "data/processed/chunks/fixed_v2_B.jsonl"
)

TEST_QUERY = "What are the requirements for model deployment?"


class TestSemanticSearch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        with SOURCE_FILE.open(encoding="utf-8") as file:

            cls.source_records = {}

            for line in file:

                if line.strip():

                    record = json.loads(line)

                    cls.source_records[
                        record["chunk_id"]
                    ] = record

        cls.engine = SemanticSearchEngine()

        cls.addClassCleanup(cls.engine.close)

        cls.baseline = cls.engine.search(
            TEST_QUERY,
            top_k=5,
        )

    def test_01_initialisation(self):

        self.assertIsNotNone(self.engine.client)
        self.assertIsNotNone(self.engine.model)

        self.assertEqual(
            self.engine.model.get_sentence_embedding_dimension(),
            384,
        )

        self.assertGreaterEqual(
            self.engine.initialisation_ms,
            0,
        )

    def test_02_empty_query(self):

        for query in ["", " ", "\n", "\t"]:

            with self.subTest(query=query):

                with self.assertRaises(ValueError):

                    self.engine.search(query)

    def test_03_invalid_query_type(self):

        for query in [None, 123, [], {}]:

            with self.subTest(query=query):

                with self.assertRaises(TypeError):

                    self.engine.search(query)

    def test_04_oversized_query(self):

        query = "deployment " * 1000

        with self.assertRaises(ValueError):

            self.engine.search(query)

    def test_05_invalid_top_k(self):

        for top_k in [
            0,
            -1,
            MAX_TOP_K + 1,
            1.5,
            True,
            None,
        ]:

            with self.subTest(top_k=top_k):

                with self.assertRaises(ValueError):

                    self.engine.search(
                        TEST_QUERY,
                        top_k=top_k,
                    )

    def test_06_invalid_score_threshold(self):

        for threshold in [
            -1.1,
            1.1,
            float("nan"),
            float("inf"),
            "invalid",
            True,
        ]:

            with self.subTest(threshold=threshold):

                with self.assertRaises(ValueError):

                    self.engine.search(
                        TEST_QUERY,
                        score_threshold=threshold,
                    )

    def test_07_result_count(self):

        response = self.baseline

        self.assertEqual(response["top_k"], 5)

        self.assertEqual(
            response["result_count"],
            5,
        )

        self.assertEqual(
            len(response["results"]),
            5,
        )

        self.assertEqual(
            response["collection"],
            COLLECTION_NAME,
        )

        self.assertEqual(
            response["retrieval_strategy"],
            "semantic",
        )

    def test_08_rank_and_score_order(self):

        results = self.baseline["results"]

        ranks = [
            result["rank"]
            for result in results
        ]

        scores = [
            result["score"]
            for result in results
        ]

        self.assertEqual(
            ranks,
            list(range(1, len(results) + 1)),
        )

        self.assertEqual(
            scores,
            sorted(scores, reverse=True),
        )

        for score in scores:

            self.assertTrue(math.isfinite(score))

            self.assertGreaterEqual(
                score,
                -1.000001,
            )

            self.assertLessEqual(
                score,
                1.000001,
            )

    def test_09_unique_chunk_identities(self):

        results = self.baseline["results"]

        chunk_ids = [
            result["chunk_id"]
            for result in results
        ]

        point_ids = [
            result["point_id"]
            for result in results
        ]

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids)),
        )

        self.assertEqual(
            len(point_ids),
            len(set(point_ids)),
        )

        self.assertEqual(
            self.baseline["unique_document_count"],
            len({
                result["document_id"]
                for result in results
            }),
        )

    def test_10_source_payload_integrity(self):

        fields = [
            "chunk_id",
            "document_id",
            "title",
            "source",
            "file_path",
            "chunk_index",
            "character_start",
            "character_end",
            "text",
        ]

        for result in self.baseline["results"]:

            chunk_id = result["chunk_id"]

            self.assertIn(
                chunk_id,
                self.source_records,
            )

            source = self.source_records[chunk_id]

            for field in fields:

                with self.subTest(
                    chunk_id=chunk_id,
                    field=field,
                ):

                    self.assertEqual(
                        result[field],
                        source[field],
                    )

            self.assertEqual(
                result["document_types"],
                source["document_type_candidates"],
            )

            self.assertTrue(
                (PROJECT_DIR / result["file_path"]).is_file()
            )

            self.assertLess(
                result["character_start"],
                result["character_end"],
            )

    def test_11_document_type_filter(self):

        response = self.engine.search(
            TEST_QUERY,
            top_k=5,
            document_type="standard",
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for result in response["results"]:

            self.assertIn(
                "standard",
                result["document_types"],
            )

    def test_12_document_id_filter(self):

        document_id = self.baseline[
            "results"
        ][0]["document_id"]

        response = self.engine.search(
            TEST_QUERY,
            top_k=5,
            document_id=document_id,
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for result in response["results"]:

            self.assertEqual(
                result["document_id"],
                document_id,
            )

        self.assertEqual(
            response["unique_document_count"],
            1,
        )

    def test_13_combined_filters(self):

        source = next(
            record
            for record in self.source_records.values()
            if "standard" in record[
                "document_type_candidates"
            ]
        )

        document_id = source["document_id"]

        response = self.engine.search(
            TEST_QUERY,
            top_k=3,
            document_type="standard",
            document_id=document_id,
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for result in response["results"]:

            self.assertEqual(
                result["document_id"],
                document_id,
            )

            self.assertIn(
                "standard",
                result["document_types"],
            )

    def test_14_nonexistent_document(self):

        response = self.engine.search(
            TEST_QUERY,
            document_id="nonexistent_test_document",
        )

        self.assertEqual(
            response["result_count"],
            0,
        )

        self.assertEqual(
            response["results"],
            [],
        )

        self.assertEqual(
            response["unique_document_count"],
            0,
        )

    def test_15_score_threshold(self):

        scores = [
            result["score"]
            for result in self.baseline["results"]
        ]

        threshold = (
            scores[0] + scores[-1]
        ) / 2

        response = self.engine.search(
            TEST_QUERY,
            top_k=5,
            score_threshold=threshold,
        )

        self.assertGreater(
            response["result_count"],
            0,
        )

        for result in response["results"]:

            self.assertGreaterEqual(
                result["score"] + 1e-6,
                threshold,
            )

        expected_ids = [
            result["chunk_id"]
            for result in self.baseline["results"]
            if result["score"] >= threshold
        ]

        actual_ids = [
            result["chunk_id"]
            for result in response["results"]
        ]

        self.assertEqual(
            actual_ids,
            expected_ids,
        )

    def test_16_repeatability(self):

        repeated = self.engine.search(
            TEST_QUERY,
            top_k=5,
        )

        original = self.baseline["results"]

        self.assertEqual(
            len(original),
            len(repeated["results"]),
        )

        for first, second in zip(
            original,
            repeated["results"],
        ):

            self.assertEqual(
                first["chunk_id"],
                second["chunk_id"],
            )

            self.assertAlmostEqual(
                first["score"],
                second["score"],
                places=5,
            )

    def test_17_json_serialisation(self):

        encoded = json.dumps(
            self.baseline,
            ensure_ascii=False,
            allow_nan=False,
        )

        decoded = json.loads(encoded)

        self.assertEqual(
            decoded,
            self.baseline,
        )

    def test_18_latency_instrumentation(self):

        latency = self.baseline["latency_ms"]

        for key in [
            "query_embedding",
            "vector_retrieval",
            "total",
        ]:

            self.assertTrue(
                math.isfinite(latency[key])
            )

            self.assertGreaterEqual(
                latency[key],
                0,
            )

        self.assertGreaterEqual(
            latency["total"] + 1e-6,
            latency["query_embedding"]
            + latency["vector_retrieval"],
        )

    def test_19_query_whitespace(self):

        response = self.engine.search(
            "  " + TEST_QUERY + "  ",
            top_k=5,
        )

        self.assertEqual(
            response["query"],
            TEST_QUERY,
        )

        self.assertEqual(
            [
                result["chunk_id"]
                for result in response["results"]
            ],
            [
                result["chunk_id"]
                for result in self.baseline["results"]
            ],
        )

    def test_20_closed_engine(self):

        engine = SemanticSearchEngine.__new__(
            SemanticSearchEngine
        )

        engine.client = None
        engine.model = None

        engine.close()
        engine.close()

        with self.assertRaises(RuntimeError):

            engine.search(TEST_QUERY)


if __name__ == "__main__":

    unittest.main(verbosity=2)
