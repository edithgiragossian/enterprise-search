
import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata

from collections import Counter
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    PROJECT_DIR
    / "data/processed/chunks/fixed_v2_B.jsonl"
)

INDEX_PATH = (
    PROJECT_DIR
    / "data/processed/bm25_fixed_v2_B.sqlite"
)

EXPECTED_SOURCE_HASH = (
    "e9aa55142199ddb539d6217a72612d6cc7"
    "d995efc4189d64ae675c4ad7a85493"
)

EXPECTED_INDEX_HASH = (
    "6a363b630cef4ad1dac1d6ef10275293d"
    "fa855d0538a7356024103dba57be347"
)

EXPECTED_CHUNKS = 11999
EXPECTED_DOCUMENTS = 1000
EXPECTED_TOKENS = 1742266
EXPECTED_VOCABULARY = 60985
EXPECTED_POSTINGS = 1323106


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


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def reference_tokenize(text):

    normalised = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    matches = re.findall(
        r"[^\W_]+(?:[_.:/-][^\W_]+)*",
        normalised,
        flags=re.UNICODE,
    )

    tokens = []

    for term in matches:

        tokens.append(term)

        components = re.split(
            r"[_.:/-]+",
            term,
        )

        if len(components) > 1:

            tokens.extend(
                component
                for component in components
                if component
            )

    return tokens


def load_source():

    require(
        sha256_file(SOURCE_FILE)
        == EXPECTED_SOURCE_HASH,
        "Source fingerprint mismatch.",
    )

    records = {}

    with SOURCE_FILE.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            chunk_id = record["chunk_id"]

            require(
                chunk_id not in records,
                f"Duplicate source chunk: {chunk_id}",
            )

            require(
                sha256_text(record["text"])
                == record["chunk_sha256"],
                f"Source text hash mismatch: {chunk_id}",
            )

            records[chunk_id] = record

    require(
        len(records) == EXPECTED_CHUNKS,
        "Unexpected source chunk count.",
    )

    require(
        len({
            record["document_id"]
            for record in records.values()
        }) == EXPECTED_DOCUMENTS,
        "Unexpected source document count.",
    )

    return records


def validate_chunks(connection, records):

    seen = set()

    expected_frequencies = Counter()
    expected_postings = Counter()
    expected_types = set()

    total_tokens = 0

    rows = connection.execute("""
        SELECT
            chunk_id,
            document_id,
            token_count,
            payload
        FROM chunks
        ORDER BY chunk_id
    """)

    for (
        chunk_id,
        document_id,
        token_count,
        payload,
    ) in rows:

        require(
            chunk_id in records,
            f"Unknown indexed chunk: {chunk_id}",
        )

        require(
            chunk_id not in seen,
            f"Duplicate indexed chunk: {chunk_id}",
        )

        source = records[chunk_id]

        require(
            json.loads(payload) == source,
            f"Payload mismatch: {chunk_id}",
        )

        require(
            document_id == source["document_id"],
            f"Document identity mismatch: {chunk_id}",
        )

        tokens = reference_tokenize(
            source["text"]
        )

        counts = Counter(tokens)

        require(
            len(tokens) == token_count,
            f"Token count mismatch: {chunk_id}",
        )

        require(
            token_count > 0,
            f"Empty lexical chunk: {chunk_id}",
        )

        total_tokens += token_count

        expected_frequencies.update(
            counts.keys()
        )

        expected_postings.update({
            (term, chunk_id): frequency
            for term, frequency
            in counts.items()
        })

        expected_types.update(
            (document_type, chunk_id)
            for document_type
            in source["document_type_candidates"]
        )

        seen.add(chunk_id)

        if len(seen) % 1000 == 0:

            print(
                f"Validated {len(seen):,}/"
                f"{EXPECTED_CHUNKS:,} chunks",
                flush=True,
            )

    require(
        seen == set(records),
        "Indexed chunk coverage mismatch.",
    )

    require(
        total_tokens == EXPECTED_TOKENS,
        "Total lexical token mismatch.",
    )

    print("Source payload validation: PASSED")
    print("Chunk identity validation: PASSED")
    print("Lexical token validation: PASSED")

    return (
        expected_frequencies,
        expected_postings,
        expected_types,
        total_tokens,
    )


def validate_terms(connection, expected):

    seen = set()

    for term, frequency in connection.execute("""
        SELECT term, document_frequency
        FROM terms
    """):

        require(
            term in expected,
            f"Unexpected indexed term: {term}",
        )

        require(
            frequency == expected[term],
            f"Document frequency mismatch: {term}",
        )

        require(
            term not in seen,
            f"Duplicate indexed term: {term}",
        )

        seen.add(term)

    require(
        seen == set(expected),
        "Vocabulary coverage mismatch.",
    )

    require(
        len(seen) == EXPECTED_VOCABULARY,
        "Unexpected vocabulary size.",
    )

    print(
        f"Vocabulary validated: {len(seen):,}"
    )

    print("Document frequencies: PASSED")


def validate_postings(connection, expected):

    count = 0

    rows = connection.execute("""
        SELECT
            term,
            chunk_id,
            term_frequency
        FROM postings
    """)

    for term, chunk_id, frequency in rows:

        key = (term, chunk_id)

        require(
            key in expected,
            f"Unexpected posting: {key}",
        )

        require(
            expected[key] == frequency,
            f"Term frequency mismatch: {key}",
        )

        del expected[key]

        count += 1

        if count % 250000 == 0:

            print(
                f"Validated {count:,} postings",
                flush=True,
            )

    require(
        not expected,
        "Expected postings missing from index.",
    )

    require(
        count == EXPECTED_POSTINGS,
        "Unexpected posting count.",
    )

    print(f"Postings validated: {count:,}")
    print("Term frequencies: PASSED")


def validate_document_types(
    connection,
    expected,
):

    actual = set(connection.execute("""
        SELECT document_type, chunk_id
        FROM chunk_types
    """))

    require(
        actual == expected,
        "Document-type associations mismatch.",
    )

    print(
        "Document-type associations: "
        f"{len(actual):,}"
    )

    print("Metadata associations: PASSED")


def validate_metadata(
    connection,
    total_tokens,
):

    metadata = {
        key: json.loads(value)
        for key, value
        in connection.execute(
            "SELECT key, value FROM metadata"
        )
    }

    expected = {
        "schema_version": 1,
        "tokenizer_version": "technical_lexical_v1",
        "source_sha256": EXPECTED_SOURCE_HASH,
        "source_file": (
            "data/processed/chunks/fixed_v2_B.jsonl"
        ),
        "chunk_count": EXPECTED_CHUNKS,
        "document_count": EXPECTED_DOCUMENTS,
        "total_tokens": total_tokens,
        "vocabulary_size": EXPECTED_VOCABULARY,
        "posting_count": EXPECTED_POSTINGS,
        "empty_token_chunks": 0,
    }

    require(
        set(metadata)
        == set(expected) | {"average_chunk_length"},
        "Unexpected metadata fields.",
    )

    for key, value in expected.items():

        require(
            metadata[key] == value,
            f"Metadata mismatch: {key}",
        )

    require(
        math.isclose(
            metadata["average_chunk_length"],
            total_tokens / EXPECTED_CHUNKS,
            rel_tol=1e-12,
        ),
        "Average chunk length mismatch.",
    )

    print("Corpus statistics: PASSED")
    print("Index configuration: PASSED")


def main():

    started = time.perf_counter()

    print("=" * 60)
    print("INDEPENDENT BM25 INDEX VALIDATION")
    print("=" * 60)

    initial_hash = sha256_file(INDEX_PATH)

    require(
        initial_hash == EXPECTED_INDEX_HASH,
        "Baseline database fingerprint mismatch.",
    )

    records = load_source()

    print("Source fingerprint: PASSED")
    print("Baseline database fingerprint: PASSED")

    connection = sqlite3.connect(
        INDEX_PATH.resolve().as_uri()
        + "?mode=ro",
        uri=True,
    )

    try:

        connection.execute(
            "PRAGMA query_only = ON"
        )

        require(
            connection.execute(
                "PRAGMA integrity_check"
            ).fetchall() == [("ok",)],
            "SQLite integrity check failed.",
        )

        require(
            not connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall(),
            "Foreign-key integrity failure.",
        )

        print("SQLite integrity: PASSED")
        print("Foreign-key integrity: PASSED")

        (
            frequencies,
            postings,
            document_types,
            total_tokens,
        ) = validate_chunks(
            connection,
            records,
        )

        validate_terms(
            connection,
            frequencies,
        )

        validate_postings(
            connection,
            postings,
        )

        validate_document_types(
            connection,
            document_types,
        )

        validate_metadata(
            connection,
            total_tokens,
        )

    finally:

        connection.close()

    final_hash = sha256_file(INDEX_PATH)

    require(
        final_hash == initial_hash,
        "Database modified during validation.",
    )

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Documents: {EXPECTED_DOCUMENTS:,}")
    print(f"Chunks: {EXPECTED_CHUNKS:,}")
    print(f"Lexical tokens: {EXPECTED_TOKENS:,}")
    print(f"Vocabulary: {EXPECTED_VOCABULARY:,}")
    print(f"Postings: {EXPECTED_POSTINGS:,}")
    print(f"Duration: {elapsed:.2f} seconds")
    print(f"Database SHA-256: {final_hash}")
    print("Database unchanged: PASSED")
    print("Independent index validation: PASSED")


if __name__ == "__main__":
    main()
