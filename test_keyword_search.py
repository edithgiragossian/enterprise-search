
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import keyword_search as pipeline

from keyword_search import (
    KeywordSearchEngine,
    INDEX_PATH,
    SOURCE_FILE,
    MAX_TOP_K,
    tokenize,
)

from validate_keyword_index import (
    reference_tokenize,
)


PROJECT_DIR = Path(__file__).resolve().parent

TEST_QUERY = "model deployment requirements"


def reference_bm25(
    records,
    query,
    k1=1.5,
    b=0.75,
    document_type=None,
    document_id=None,
):

    query_terms = sorted(
        set(reference_tokenize(query))
    )

    corpus = {
        chunk_id: Counter(
            reference_tokenize(record["text"])
        )
        for chunk_id, record
        in records.items()
    }

    corpus_size = len(corpus)

    lengths = {
        chunk_id: sum(counts.values())
        for chunk_id, counts
        in corpus.items()
    }

    average_length = (
        sum(lengths.values()) / corpus_size
    )

    frequencies = {
        term: sum(
            term in counts
            for counts in corpus.values()
        )
        for term in query_terms
    }

    scores = []

    for chunk_id, counts in corpus.items():

        record = records[chunk_id]

        if (
            document_id is not None
            and record["document_id"] != document_id
        ):
            continue

        if (
            document_type is not None
            and document_type not in
            record["document_type_candidates"]
        ):
            continue

        score = 0.0

        for term in query_terms:

            frequency = counts.get(term, 0)

            if not frequency:
                continue

            df = frequencies[term]

            idf = math.log(
                1 + (
                    corpus_size - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b
                + b * lengths[chunk_id]
                / average_length
            )

            score += (
                idf
                * frequency
                * (k1 + 1)
                / denominator
            )

        if score > 0:

            scores.append((chunk_id, score))

    return sorted(
        scores,
        key=lambda item: (-item[1], item[0]),
    )


class TestTokenizer(unittest.TestCase):

    def test_basic_tokenisation(self):

        self.assertEqual(
            tokenize("Model deployment!"),
            ["model", "deployment"],
        )

    def test_technical_identifier(self):

        self.assertEqual(
            tokenize("ERR_CONNECTION_TIMEOUT"),
            [
                "err_connection_timeout",
                "err",
                "connection",
                "timeout",
            ],
        )

    def test_dotted_identifier(self):

        self.assertEqual(
            tokenize("api.v1.generate"),
            [
                "api.v1.generate",
                "api",
                "v1",
                "generate",
            ],
        )

    def test_hyphenated_identifier(self):

        self.assertEqual(
            tokenize("read-only"),
            ["read-only", "read", "only"],
        )

    def test_unicode_normalisation(self):

        self.assertEqual(
            tokenize("ＭＯＤＥＬ Straße"),
            ["model", "strasse"],
        )

    def test_empty_tokenisation(self):

        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("!!!"), [])

    def test_invalid_tokenizer_input(self):

        for value in (None, 123, [], {}):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    tokenize(value)


class TestKeywordSearch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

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

        cls.engine = KeywordSearchEngine()

        cls.addClassCleanup(
            cls.engine.close
        )

        cls.baseline = cls.engine.search(
            TEST_QUERY,
            top_k=5,
        )

    def test_initialisation(self):

        self.assertEqual(
            self.engine.corpus_size,
            11999,
        )

        self.assertGreater(
            self.engine.average_length,
            0,
        )

    def test_invalid_parameters(self):

        for k1 in (
            0, -1, True, None,
            float("nan"), float("inf"),
        ):

            with self.subTest(k1=k1):

                with self.assertRaises(ValueError):

                    KeywordSearchEngine(k1=k1)

        for b in (
            -0.1, 1.1, True, None,
            float("nan"), float("inf"),
        ):

            with self.subTest(b=b):

                with self.assertRaises(ValueError):

                    KeywordSearchEngine(b=b)

    def test_idf_formula(self):

        for df in (1, 100, 1000, 11999):

            expected = math.log(
                1 + (
                    11999 - df + 0.5
                ) / (df + 0.5)
            )

            self.assertAlmostEqual(
                self.engine.inverse_document_frequency(
                    df
                ),
                expected,
                places=12,
            )

    def test_rare_terms_have_higher_idf(self):

        self.assertGreater(
            self.engine.inverse_document_frequency(1),
            self.engine.inverse_document_frequency(1000),
        )

    def test_invalid_document_frequency(self):

        for value in (0, -1, 12000, True, 1.5):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.engine.inverse_document_frequency(
                        value
                    )

    def test_term_score_formula(self):

        tf = 4
        df = 100
        length = 150

        idf = math.log(
            1 + (11999 - df + 0.5)
            / (df + 0.5)
        )

        expected = (
            idf * tf * 2.5
            / (
                tf + 1.5 * (
                    0.25
                    + 0.75 * length
                    / self.engine.average_length
                )
            )
        )

        self.assertAlmostEqual(
            self.engine.term_score(
                tf, df, length
            ),
            expected,
            places=12,
        )

    def test_invalid_term_frequency(self):

        for tf, length in (
            (0, 100),
            (-1, 100),
            (101, 100),
            (True, 100),
            (1, 0),
        ):

            with self.subTest(tf=tf, length=length):

                with self.assertRaises(ValueError):

                    self.engine.term_score(
                        tf, 100, length
                    )

    def test_term_frequency_saturation(self):

        scores = [
            self.engine.term_score(
                frequency, 100, 150
            )
            for frequency in (1, 2, 3)
        ]

        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[2], scores[1])

        self.assertGreater(
            scores[1] - scores[0],
            scores[2] - scores[1],
        )

    def test_length_normalisation(self):

        self.assertGreater(
            self.engine.term_score(3, 100, 50),
            self.engine.term_score(3, 100, 300),
        )

    def test_empty_queries(self):

        for query in ("", " ", "\n\t", "!!!"):

            with self.subTest(query=query):

                with self.assertRaises(ValueError):

                    self.engine.search(query)

    def test_invalid_query_types(self):

        for query in (None, 123, [], {}):

            with self.subTest(query=query):

                with self.assertRaises(TypeError):

                    self.engine.search(query)

    def test_oversized_queries(self):

        for query in (
            "a" * 10001,
            "model " * 257,
        ):

            with self.subTest(length=len(query)):

                with self.assertRaises(ValueError):

                    self.engine.search(query)

    def test_invalid_top_k(self):

        for value in (
            0, -1, MAX_TOP_K + 1,
            1.5, True, None,
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.engine.search(
                        TEST_QUERY,
                        top_k=value,
                    )

    def test_result_count(self):

        self.assertEqual(
            self.baseline["result_count"],
            5,
        )

        self.assertEqual(
            self.baseline["retrieval_strategy"],
            "bm25",
        )

        self.assertEqual(
            self.baseline["score_type"],
            "bm25_relevance",
        )

    def test_rank_and_score_order(self):

        results = self.baseline["results"]

        self.assertEqual(
            [item["rank"] for item in results],
            list(range(1, 6)),
        )

        scores = [
            item["score"]
            for item in results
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

    def test_unique_chunk_ids(self):

        results = self.baseline["results"]

        self.assertEqual(
            len({
                item["chunk_id"]
                for item in results
            }),
            len(results),
        )

        self.assertEqual(
            len({
                item["document_id"]
                for item in results
            }),
            self.baseline["unique_document_count"],
        )

    def test_payload_integrity(self):

        fields = (
            "document_id",
            "title",
            "source",
            "file_path",
            "chunk_index",
            "character_start",
            "character_end",
            "text",
        )

        for result in self.baseline["results"]:

            source = self.records[
                result["chunk_id"]
            ]

            for field in fields:

                self.assertEqual(
                    result[field],
                    source[field],
                )

            self.assertEqual(
                result["document_types"],
                source["document_type_candidates"],
            )

            self.assertTrue(
                (PROJECT_DIR / result["file_path"])
                .is_file()
            )

    def test_matched_terms(self):

        query_terms = set(
            self.baseline["query_terms"]
        )

        for result in self.baseline["results"]:

            expected = (
                query_terms
                & set(
                    reference_tokenize(
                        result["text"]
                    )
                )
            )

            self.assertEqual(
                set(result["matched_terms"]),
                expected,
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

        for result in response["results"]:

            self.assertIn(
                "prd",
                result["document_types"],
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

        for result in response["results"]:

            self.assertEqual(
                result["document_id"],
                document_id,
            )

    def test_combined_filters(self):

        filtered = self.engine.search(
            TEST_QUERY,
            document_type="prd",
            top_k=1,
        )

        self.assertGreater(
            filtered["result_count"],
            0,
        )

        document_id = filtered[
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

        for result in response["results"]:

            self.assertIn(
                "prd",
                result["document_types"],
            )

            self.assertEqual(
                result["document_id"],
                document_id,
            )

    def test_invalid_filters(self):

        for field in (
            "document_type",
            "document_id",
        ):

            for value in ("", " ", 123, True, []):

                with self.subTest(
                    field=field,
                    value=value,
                ):

                    with self.assertRaises(ValueError):

                        self.engine.search(
                            TEST_QUERY,
                            **{field: value},
                        )

    def test_nonexistent_document(self):

        response = self.engine.search(
            TEST_QUERY,
            document_id="nonexistent_document",
        )

        self.assertEqual(
            response["result_count"],
            0,
        )

    def test_nonexistent_keyword(self):

        response = self.engine.search(
            "zznonexistentkeywordxyz123"
        )

        self.assertEqual(
            response["candidate_count"],
            0,
        )

        self.assertEqual(
            response["results"],
            [],
        )

    def test_case_insensitivity(self):

        lower = self.engine.search("slo")
        upper = self.engine.search("SLO")

        self.assertEqual(
            lower["results"],
            upper["results"],
        )

    def test_repeated_query_terms(self):

        first = self.engine.search("rollback")

        second = self.engine.search(
            "rollback rollback rollback"
        )

        self.assertEqual(
            first["results"],
            second["results"],
        )

    def test_repeatability(self):

        repeated = self.engine.search(
            TEST_QUERY,
            top_k=5,
        )

        self.assertEqual(
            repeated["results"],
            self.baseline["results"],
        )

    def test_query_whitespace(self):

        response = self.engine.search(
            "  " + TEST_QUERY + "  ",
            top_k=5,
        )

        self.assertEqual(
            response["results"],
            self.baseline["results"],
        )

    def test_sql_injection_resistance(self):

        response = self.engine.search(
            TEST_QUERY,
            document_id="' OR 1=1 --",
        )

        self.assertEqual(
            response["result_count"],
            0,
        )

        repeated = self.engine.search(
            TEST_QUERY,
            top_k=5,
        )

        self.assertEqual(
            repeated["results"],
            self.baseline["results"],
        )

    def test_reference_bm25_equivalence(self):

        for query in (
            TEST_QUERY,
            "rollback",
            "SLO",
            "incident escalation procedure",
        ):

            with self.subTest(query=query):

                expected = reference_bm25(
                    self.records,
                    query,
                )

                actual = self.engine.search(
                    query,
                    top_k=10,
                )

                self.assertEqual(
                    actual["candidate_count"],
                    len(expected),
                )

                self.assertEqual(
                    [
                        result["chunk_id"]
                        for result in actual["results"]
                    ],
                    [
                        chunk_id
                        for chunk_id, score
                        in expected[:10]
                    ],
                )

                for result, (_, score) in zip(
                    actual["results"],
                    expected[:10],
                ):

                    self.assertAlmostEqual(
                        result["score"],
                        score,
                        places=10,
                    )

    def test_filtered_reference_equivalence(self):

        expected = reference_bm25(
            self.records,
            TEST_QUERY,
            document_type="prd",
        )

        actual = self.engine.search(
            TEST_QUERY,
            top_k=10,
            document_type="prd",
        )

        self.assertEqual(
            actual["candidate_count"],
            len(expected),
        )

        self.assertEqual(
            [
                result["chunk_id"]
                for result in actual["results"]
            ],
            [
                chunk_id
                for chunk_id, score
                in expected[:10]
            ],
        )

        for result, (_, score) in zip(
            actual["results"],
            expected[:10],
        ):

            self.assertAlmostEqual(
                result["score"],
                score,
                places=10,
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

        self.assertTrue(
            all(
                math.isfinite(value)
                and value >= 0
                for value in latency.values()
            )
        )

        self.assertGreaterEqual(
            latency["total"],
            latency["tokenisation"]
            + latency["scoring_and_ranking"]
            + latency["payload_retrieval"],
        )

    def test_cli_json_output(self):

        completed = subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / "keyword_search.py"),
                "--query",
                TEST_QUERY,
                "--top-k",
                "3",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )

        response = json.loads(
            completed.stdout
        )

        self.assertEqual(
            response["result_count"],
            3,
        )

        self.assertEqual(
            response["results"],
            self.baseline["results"][:3],
        )

    def test_read_only_database(self):

        with self.assertRaises(
            sqlite3.OperationalError
        ):

            self.engine.connection.execute(
                "DELETE FROM metadata"
            )

    def test_context_manager_cleanup(self):

        with KeywordSearchEngine() as engine:

            connection = engine.connection

            self.assertIsNotNone(connection)

        self.assertIsNone(engine.connection)

        with self.assertRaises(
            sqlite3.ProgrammingError
        ):

            connection.execute("SELECT 1")

        engine.close()

        with self.assertRaises(RuntimeError):

            engine.search(TEST_QUERY)


class TestIndexLifecycle(unittest.TestCase):

    def test_build_reuse_rebuild_and_recovery(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            source = root / "chunks.jsonl"
            index = root / "test.sqlite"

            texts = [
                "rollback rollback deployment",
                "deployment model requirements",
                "rollback rollback deployment",
                "incident escalation",
            ]

            records = []

            for position, text in enumerate(texts):

                records.append({
                    "chunk_id": f"chunk_{position}",
                    "document_id": f"document_{position}",
                    "title": f"Test document {position}",
                    "source": "test",
                    "file_path": "test.txt",
                    "text": text,
                    "chunk_sha256": (
                        hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest()
                    ),
                    "chunking_strategy": "fixed_token",
                    "normalisation_version": "v2",
                    "configuration": "B",
                    "document_type_candidates": ["prd"],
                    "chunk_index": 0,
                    "character_start": 0,
                    "character_end": len(text),
                })

            source.write_text(
                "".join(
                    json.dumps(
                        record,
                        sort_keys=True,
                    ) + "\n"
                    for record in records
                ),
                encoding="utf-8",
            )

            source_hash = pipeline.sha256_file(
                source
            )

            with patch.multiple(
                pipeline,
                PROJECT_DIR=root,
                SOURCE_FILE=source,
                INDEX_PATH=index,
                EXPECTED_SOURCE_HASH=source_hash,
                EXPECTED_CHUNKS=4,
                EXPECTED_DOCUMENTS=4,
            ):

                with patch("builtins.print"):

                    metadata = pipeline.build_index()

                    original_hash = (
                        pipeline.sha256_file(index)
                    )

                    reused = pipeline.build_index()

                    self.assertEqual(
                        metadata,
                        reused,
                    )

                    self.assertEqual(
                        original_hash,
                        pipeline.sha256_file(index),
                    )

                    with KeywordSearchEngine() as engine:

                        response = engine.search(
                            "rollback"
                        )

                        self.assertEqual(
                            [
                                result["chunk_id"]
                                for result in response["results"]
                            ],
                            ["chunk_0", "chunk_2"],
                        )

                        self.assertEqual(
                            response["results"][0]["score"],
                            response["results"][1]["score"],
                        )

                    with patch.object(
                        pipeline,
                        "tokenize",
                        side_effect=KeyboardInterrupt,
                    ):

                        with self.assertRaises(
                            KeyboardInterrupt
                        ):

                            pipeline.build_index(
                                rebuild=True
                            )

                    self.assertEqual(
                        original_hash,
                        pipeline.sha256_file(index),
                    )

                    self.assertFalse(
                        index.with_suffix(
                            ".sqlite.tmp"
                        ).exists()
                    )

                    rebuilt = pipeline.build_index(
                        rebuild=True
                    )

                    self.assertEqual(
                        metadata,
                        rebuilt,
                    )

                    with KeywordSearchEngine() as engine:

                        response = engine.search(
                            "rollback"
                        )

                        self.assertEqual(
                            response["result_count"],
                            2,
                        )

    def test_missing_index(self):

        with tempfile.TemporaryDirectory() as directory:

            missing = (
                Path(directory) / "missing.sqlite"
            )

            with patch.object(
                pipeline,
                "INDEX_PATH",
                missing,
            ):

                with self.assertRaises(ValueError):

                    KeywordSearchEngine()


if __name__ == "__main__":
    unittest.main(verbosity=2)
