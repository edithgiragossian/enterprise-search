
import argparse
import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata

from collections import Counter, defaultdict
from pathlib import Path


# Configuration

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

EXPECTED_CHUNKS = 11999
EXPECTED_DOCUMENTS = 1000

SCHEMA_VERSION = 1
TOKENIZER_VERSION = "technical_lexical_v1"

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

DEFAULT_TOP_K = 5
MAX_TOP_K = 100

MAX_QUERY_CHARACTERS = 10000
MAX_QUERY_TERMS = 256

TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:[_.:/-][^\W_]+)*",
    flags=re.UNICODE,
)

COMPONENT_PATTERN = re.compile(r"[_.:/-]+")


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def tokenize(text):

    require(
        isinstance(text, str),
        "Tokenizer input must be a string.",
    )

    text = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    tokens = []

    for match in TOKEN_PATTERN.finditer(text):

        term = match.group()

        tokens.append(term)

        components = COMPONENT_PATTERN.split(term)

        if len(components) > 1:

            tokens.extend(
                component
                for component in components
                if component
            )

    return tokens


def load_chunks():

    require(
        SOURCE_FILE.is_file(),
        "Source dataset does not exist.",
    )

    require(
        sha256_file(SOURCE_FILE)
        == EXPECTED_SOURCE_HASH,
        "Source dataset fingerprint mismatch.",
    )

    chunks = []
    chunk_ids = set()
    document_ids = set()

    with SOURCE_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            if not line.strip():
                continue

            chunk = json.loads(line)

            chunk_id = chunk["chunk_id"]

            require(
                chunk_id not in chunk_ids,
                f"Duplicate chunk at line {line_number}",
            )

            require(
                isinstance(chunk["text"], str)
                and bool(chunk["text"].strip()),
                f"Empty chunk: {chunk_id}",
            )

            require(
                sha256_text(chunk["text"])
                == chunk["chunk_sha256"],
                f"Chunk hash mismatch: {chunk_id}",
            )

            require(
                chunk["chunking_strategy"]
                == "fixed_token"
                and chunk["normalisation_version"]
                == "v2"
                and chunk["configuration"] == "B",
                f"Unexpected configuration: {chunk_id}",
            )

            require(
                isinstance(
                    chunk["document_type_candidates"],
                    list,
                )
                and all(
                    isinstance(value, str)
                    for value in
                    chunk["document_type_candidates"]
                ),
                f"Invalid document types: {chunk_id}",
            )

            chunk_ids.add(chunk_id)
            document_ids.add(chunk["document_id"])
            chunks.append(chunk)

    require(
        len(chunks) == EXPECTED_CHUNKS,
        "Unexpected source chunk count.",
    )

    require(
        len(document_ids) == EXPECTED_DOCUMENTS,
        "Unexpected source document count.",
    )

    return sorted(
        chunks,
        key=lambda chunk: chunk["chunk_id"],
    )


def create_schema(connection):

    connection.executescript("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            token_count INTEGER NOT NULL
                CHECK (token_count >= 0),
            payload TEXT NOT NULL
        );

        CREATE TABLE terms (
            term TEXT PRIMARY KEY,
            document_frequency INTEGER NOT NULL
                CHECK (document_frequency > 0)
        );

        CREATE TABLE postings (
            term TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            term_frequency INTEGER NOT NULL
                CHECK (term_frequency > 0),

            PRIMARY KEY (term, chunk_id),

            FOREIGN KEY (term)
                REFERENCES terms(term),

            FOREIGN KEY (chunk_id)
                REFERENCES chunks(chunk_id)
        ) WITHOUT ROWID;

        CREATE TABLE chunk_types (
            document_type TEXT NOT NULL,
            chunk_id TEXT NOT NULL,

            PRIMARY KEY (document_type, chunk_id),

            FOREIGN KEY (chunk_id)
                REFERENCES chunks(chunk_id)
        ) WITHOUT ROWID;

        CREATE INDEX idx_chunks_document_id
            ON chunks(document_id);

        CREATE INDEX idx_postings_chunk_id
            ON postings(chunk_id);
    """)


def expected_metadata():

    return {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_version": TOKENIZER_VERSION,
        "source_sha256": EXPECTED_SOURCE_HASH,
        "source_file": str(
            SOURCE_FILE.relative_to(PROJECT_DIR)
        ),
        "chunk_count": EXPECTED_CHUNKS,
        "document_count": EXPECTED_DOCUMENTS,
    }


def read_metadata(connection):

    return {
        key: json.loads(value)
        for key, value in connection.execute(
            "SELECT key, value FROM metadata"
        )
    }


def open_read_only(path):

    connection = sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )

    connection.execute("PRAGMA query_only = ON")

    return connection


def validate_index(connection, thorough=False):

    metadata = read_metadata(connection)

    for key, value in expected_metadata().items():

        require(
            metadata.get(key) == value,
            f"Index metadata mismatch: {key}",
        )

    count, documents, total_tokens = (
        connection.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT document_id),
                SUM(token_count)
            FROM chunks
        """).fetchone()
    )

    require(
        count == EXPECTED_CHUNKS,
        "Index chunk count mismatch.",
    )

    require(
        documents == EXPECTED_DOCUMENTS,
        "Index document count mismatch.",
    )

    require(
        total_tokens > 0,
        "Index contains no lexical tokens.",
    )

    require(
        total_tokens == metadata["total_tokens"],
        "Index token count mismatch.",
    )

    require(
        math.isclose(
            total_tokens / count,
            metadata["average_chunk_length"],
            rel_tol=1e-12,
        ),
        "Average chunk length mismatch.",
    )

    if thorough:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        require(
            integrity == [("ok",)],
            "SQLite integrity check failed.",
        )

        require(
            not connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall(),
            "Foreign-key integrity check failed.",
        )

        term_count = connection.execute(
            "SELECT COUNT(*) FROM terms"
        ).fetchone()[0]

        posting_count = connection.execute(
            "SELECT COUNT(*) FROM postings"
        ).fetchone()[0]

        require(
            term_count == metadata["vocabulary_size"],
            "Vocabulary size mismatch.",
        )

        require(
            posting_count == metadata["posting_count"],
            "Posting count mismatch.",
        )

        invalid_terms = connection.execute("""
            SELECT t.term
            FROM terms AS t
            LEFT JOIN postings AS p
                ON t.term = p.term
            GROUP BY t.term
            HAVING COUNT(p.chunk_id)
                != t.document_frequency
            LIMIT 1
        """).fetchone()

        require(
            invalid_terms is None,
            "Document-frequency validation failed.",
        )

        invalid_lengths = connection.execute("""
            SELECT c.chunk_id
            FROM chunks AS c
            LEFT JOIN postings AS p
                ON c.chunk_id = p.chunk_id
            GROUP BY c.chunk_id
            HAVING COALESCE(
                SUM(p.term_frequency), 0
            ) != c.token_count
            LIMIT 1
        """).fetchone()

        require(
            invalid_lengths is None,
            "Chunk token-count validation failed.",
        )

    return metadata


def build_index(rebuild=False):

    started = time.perf_counter()

    if INDEX_PATH.exists() and not rebuild:

        connection = open_read_only(INDEX_PATH)

        try:

            metadata = validate_index(
                connection,
                thorough=True,
            )

        finally:

            connection.close()

        print("Existing BM25 index validated.")
        print(f"Indexed chunks: {metadata['chunk_count']:,}")
        print("Index reuse: PASSED")

        return metadata

    chunks = load_chunks()

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = INDEX_PATH.with_suffix(
        ".sqlite.tmp"
    )

    require(
        not temporary_path.exists(),
        "Temporary index exists. Check for another "
        "build or an interrupted previous build.",
    )

    # Exclusive creation prevents concurrent builders
    # from using the same temporary database.

    with temporary_path.open("xb"):
        pass

    connection = None

    try:

        connection = sqlite3.connect(
            temporary_path
        )

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA journal_mode = DELETE"
        )

        create_schema(connection)

        frequencies = Counter()
        posting_rows = []
        chunk_rows = []
        type_rows = []

        total_tokens = 0
        empty_token_chunks = 0

        for position, chunk in enumerate(
            chunks,
            start=1,
        ):

            chunk_id = chunk["chunk_id"]

            tokens = tokenize(chunk["text"])

            counts = Counter(tokens)

            token_count = len(tokens)

            total_tokens += token_count

            if token_count == 0:
                empty_token_chunks += 1

            frequencies.update(counts.keys())

            chunk_rows.append((
                chunk_id,
                chunk["document_id"],
                token_count,
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                ),
            ))

            posting_rows.extend(
                (term, chunk_id, frequency)
                for term, frequency in
                sorted(counts.items())
            )

            type_rows.extend(
                (document_type, chunk_id)
                for document_type in sorted(
                    set(
                        chunk[
                            "document_type_candidates"
                        ]
                    )
                )
            )

            if position % 1000 == 0:

                print(
                    f"Tokenised {position:,}/"
                    f"{len(chunks):,} chunks",
                    flush=True,
                )

        metadata = {
            **expected_metadata(),
            "total_tokens": total_tokens,
            "average_chunk_length": (
                total_tokens / len(chunks)
            ),
            "vocabulary_size": len(frequencies),
            "posting_count": len(posting_rows),
            "empty_token_chunks": empty_token_chunks,
        }

        with connection:

            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                chunk_rows,
            )

            connection.executemany(
                "INSERT INTO terms VALUES (?, ?)",
                sorted(frequencies.items()),
            )

            connection.executemany(
                "INSERT INTO postings VALUES (?, ?, ?)",
                posting_rows,
            )

            connection.executemany(
                "INSERT INTO chunk_types VALUES (?, ?)",
                type_rows,
            )

            connection.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [
                    (
                        key,
                        json.dumps(
                            value,
                            allow_nan=False,
                        ),
                    )
                    for key, value in
                    sorted(metadata.items())
                ],
            )

        validate_index(
            connection,
            thorough=True,
        )

        connection.close()
        connection = None

        temporary_path.replace(INDEX_PATH)

    except BaseException:

        if connection is not None:
            connection.close()

        temporary_path.unlink(
            missing_ok=True
        )

        raise

    elapsed = time.perf_counter() - started

    print("\nBM25 INDEX BUILD COMPLETE")
    print("=" * 50)

    print(f"Documents: {EXPECTED_DOCUMENTS:,}")
    print(f"Chunks: {EXPECTED_CHUNKS:,}")
    print(f"Lexical tokens: {total_tokens:,}")
    print(f"Vocabulary size: {len(frequencies):,}")
    print(f"Postings: {len(posting_rows):,}")
    print(f"Empty-token chunks: {empty_token_chunks:,}")

    print(
        "Average chunk length: "
        f"{metadata['average_chunk_length']:.2f}"
    )

    print(f"Build duration: {elapsed:.2f} seconds")

    print(
        "Index size: "
        f"{INDEX_PATH.stat().st_size / 1024**2:.2f} MiB"
    )

    print(
        f"Index SHA-256: {sha256_file(INDEX_PATH)}"
    )

    print("Index validation: PASSED")

    return metadata


class KeywordSearchEngine:

    def __init__(
        self,
        k1=DEFAULT_K1,
        b=DEFAULT_B,
    ):

        require(
            isinstance(k1, (int, float))
            and not isinstance(k1, bool)
            and math.isfinite(k1)
            and k1 > 0,
            "k1 must be a finite positive number.",
        )

        require(
            isinstance(b, (int, float))
            and not isinstance(b, bool)
            and math.isfinite(b)
            and 0 <= b <= 1,
            "b must be between zero and one.",
        )

        self.connection = None
        self.k1 = float(k1)
        self.b = float(b)

        started = time.perf_counter()

        try:

            require(
                INDEX_PATH.is_file(),
                "BM25 index missing. Run --build first.",
            )

            self.connection = open_read_only(
                INDEX_PATH
            )

            self.metadata = validate_index(
                self.connection
            )

            self.corpus_size = self.metadata[
                "chunk_count"
            ]

            self.average_length = self.metadata[
                "average_chunk_length"
            ]

            self.initialisation_ms = (
                time.perf_counter() - started
            ) * 1000

        except BaseException:

            self.close()
            raise

    def inverse_document_frequency(
        self,
        document_frequency,
    ):

        require(
            type(document_frequency) is int
            and 1 <= document_frequency
            <= self.corpus_size,
            "Invalid document frequency.",
        )

        return math.log1p(
            (
                self.corpus_size
                - document_frequency
                + 0.5
            )
            / (document_frequency + 0.5)
        )

    def term_score(
        self,
        term_frequency,
        document_frequency,
        chunk_length,
    ):

        require(
            type(term_frequency) is int
            and type(chunk_length) is int
            and 0 < term_frequency <= chunk_length,
            "Invalid term frequency or chunk length.",
        )

        idf = self.inverse_document_frequency(
            document_frequency
        )

        normalisation = self.k1 * (
            1 - self.b
            + self.b
            * chunk_length
            / self.average_length
        )

        return idf * (
            term_frequency * (self.k1 + 1)
        ) / (
            term_frequency + normalisation
        )

    def search(
        self,
        query,
        top_k=DEFAULT_TOP_K,
        document_type=None,
        document_id=None,
    ):

        if self.connection is None:

            raise RuntimeError(
                "Keyword search engine is closed."
            )

        started = time.perf_counter()

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        require(
            bool(query),
            "Search query cannot be empty.",
        )

        require(
            len(query) <= MAX_QUERY_CHARACTERS,
            "Query exceeds character limit.",
        )

        require(
            type(top_k) is int
            and 1 <= top_k <= MAX_TOP_K,
            f"top_k must be between 1 and {MAX_TOP_K}.",
        )

        for name, value in (
            ("document_type", document_type),
            ("document_id", document_id),
        ):

            require(
                value is None
                or (
                    isinstance(value, str)
                    and bool(value.strip())
                ),
                f"Invalid filter: {name}",
            )

        token_started = time.perf_counter()

        tokens = tokenize(query)

        require(
            bool(tokens),
            "Query contains no searchable terms.",
        )

        require(
            len(tokens) <= MAX_QUERY_TERMS,
            "Query exceeds lexical token limit.",
        )

        query_terms = sorted(set(tokens))

        tokenisation_ms = (
            time.perf_counter() - token_started
        ) * 1000

        scoring_started = time.perf_counter()

        placeholders = ",".join(
            "?" for _ in query_terms
        )

        sql = f"""
            SELECT
                p.term,
                p.chunk_id,
                p.term_frequency,
                t.document_frequency,
                c.token_count
            FROM postings AS p
            JOIN terms AS t
                ON p.term = t.term
            JOIN chunks AS c
                ON p.chunk_id = c.chunk_id
            WHERE p.term IN ({placeholders})
        """

        parameters = list(query_terms)

        if document_id is not None:

            sql += " AND c.document_id = ?"
            parameters.append(document_id)

        if document_type is not None:

            sql += """
                AND EXISTS (
                    SELECT 1
                    FROM chunk_types AS ct
                    WHERE ct.chunk_id = c.chunk_id
                    AND ct.document_type = ?
                )
            """

            parameters.append(document_type)

        sql += " ORDER BY p.term, p.chunk_id"

        scores = defaultdict(float)
        matched_terms = defaultdict(list)

        for (
            term,
            chunk_id,
            frequency,
            document_frequency,
            chunk_length,
        ) in self.connection.execute(
            sql,
            parameters,
        ):

            score = self.term_score(
                frequency,
                document_frequency,
                chunk_length,
            )

            require(
                math.isfinite(score)
                and score > 0,
                "Invalid BM25 term score.",
            )

            scores[chunk_id] += score

            matched_terms[chunk_id].append(term)

        ranked = sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        )[:top_k]

        scoring_ms = (
            time.perf_counter() - scoring_started
        ) * 1000

        payload_started = time.perf_counter()

        results = []

        for rank, (chunk_id, score) in enumerate(
            ranked,
            start=1,
        ):

            row = self.connection.execute(
                """
                SELECT payload
                FROM chunks
                WHERE chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()

            require(
                row is not None,
                f"Missing chunk payload: {chunk_id}",
            )

            payload = json.loads(row[0])

            require(
                payload["chunk_id"] == chunk_id,
                "Chunk identity mismatch.",
            )

            require(
                sha256_text(payload["text"])
                == payload["chunk_sha256"],
                "Retrieved chunk integrity failure.",
            )

            results.append({
                "rank": rank,
                "score": score,
                "chunk_id": chunk_id,
                "document_id": payload["document_id"],
                "title": payload["title"],
                "source": payload["source"],
                "file_path": payload["file_path"],
                "document_types": payload[
                    "document_type_candidates"
                ],
                "chunk_index": payload["chunk_index"],
                "character_start": payload[
                    "character_start"
                ],
                "character_end": payload[
                    "character_end"
                ],
                "matched_terms": matched_terms[
                    chunk_id
                ],
                "text": payload["text"],
            })

        payload_ms = (
            time.perf_counter() - payload_started
        ) * 1000

        total_ms = (
            time.perf_counter() - started
        ) * 1000

        return {
            "query": query,
            "query_token_count": len(tokens),
            "query_terms": query_terms,
            "retrieval_strategy": "bm25",
            "score_type": "bm25_relevance",
            "top_k": top_k,
            "candidate_count": len(scores),
            "result_count": len(results),
            "unique_document_count": len({
                result["document_id"]
                for result in results
            }),
            "parameters": {
                "k1": self.k1,
                "b": self.b,
            },
            "filters": {
                "document_type": document_type,
                "document_id": document_id,
            },
            "latency_ms": {
                "tokenisation": tokenisation_ms,
                "scoring_and_ranking": scoring_ms,
                "payload_retrieval": payload_ms,
                "total": total_ms,
            },
            "results": results,
        }

    def close(self):

        if self.connection is not None:

            self.connection.close()
            self.connection = None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()


def display_results(response):

    print("\n" + "=" * 60)
    print("ENTERPRISE BM25 SEARCH RESULTS")
    print("=" * 60)

    print(f"Query: {response['query']}")

    print(
        "Query terms: "
        + ", ".join(response["query_terms"])
    )

    print(
        f"Candidates: {response['candidate_count']:,}"
    )

    print(f"Results: {response['result_count']}")

    print(
        "Unique documents: "
        f"{response['unique_document_count']}"
    )

    if not response["results"]:

        print("\nNo matching results found.")

    for result in response["results"]:

        print("\n" + "-" * 60)

        print(
            f"Rank {result['rank']} | "
            f"BM25 score: {result['score']:.6f}"
        )

        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Chunk index: {result['chunk_index']}")
        print(f"Source: {result['source']}")

        print(
            "Document types: "
            + (
                ", ".join(result["document_types"])
                or "Unknown"
            )
        )

        print(f"File: {result['file_path']}")

        print(
            "Character offsets: "
            f"{result['character_start']}"
            f"–{result['character_end']}"
        )

        print(
            "Matched terms: "
            + ", ".join(result["matched_terms"])
        )

        print("\nRetrieved text:")
        print(result["text"])

    print("\n" + "=" * 60)
    print("SEARCH PERFORMANCE")
    print("=" * 60)

    for name, duration in response[
        "latency_ms"
    ].items():

        print(
            f"{name.replace('_', ' ').title()}: "
            f"{duration:.2f} ms"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Enterprise BM25 keyword search"
    )

    build_options = (
        parser.add_mutually_exclusive_group()
    )

    build_options.add_argument(
        "--build",
        action="store_true",
    )

    build_options.add_argument(
        "--rebuild",
        action="store_true",
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--document-type",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--k1",
        type=float,
        default=DEFAULT_K1,
    )

    parser.add_argument(
        "--b",
        type=float,
        default=DEFAULT_B,
    )

    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
    )

    args = parser.parse_args()

    if args.build or args.rebuild:

        if args.query is not None or args.json_output:

            parser.error(
                "Index building cannot be combined "
                "with query or JSON mode."
            )

        build_index(rebuild=args.rebuild)

        return

    if args.json_output and args.query is None:

        parser.error("--json requires --query.")

    with KeywordSearchEngine(
        k1=args.k1,
        b=args.b,
    ) as engine:

        if not args.json_output:

            print("=" * 60)
            print("ENTERPRISE BM25 KEYWORD SEARCH")
            print("=" * 60)

            print(
                f"Indexed chunks: "
                f"{engine.corpus_size:,}"
            )

            print(
                f"k1: {engine.k1} | b: {engine.b}"
            )

            print(
                "Initialisation: "
                f"{engine.initialisation_ms:.2f} ms"
            )

        options = {
            "top_k": args.top_k,
            "document_type": args.document_type,
            "document_id": args.document_id,
        }

        if args.query is not None:

            response = engine.search(
                args.query,
                **options,
            )

            if args.json_output:

                print(
                    json.dumps(
                        response,
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )

            else:

                display_results(response)

            return

        print("\nInteractive keyword search mode.")
        print("Type 'exit' or 'quit' to stop.")

        while True:

            try:

                query = input(
                    "\nSearch query: "
                ).strip()

                if query.lower() in {
                    "exit",
                    "quit",
                }:

                    break

                response = engine.search(
                    query,
                    **options,
                )

                display_results(response)

            except ValueError as error:

                print(f"Invalid query: {error}")

            except (KeyboardInterrupt, EOFError):

                print("\nSearch session ended.")
                break


if __name__ == "__main__":
    main()
