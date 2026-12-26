import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


import argparse
import json
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# Configuration

PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "qdrant_storage"

MANIFEST_PATH = (
    PROJECT_DIR
    / "data/processed/embedding_manifest_fixed_v2_B.json"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "enterprise_fixed_v2_b"

VECTOR_SIZE = 384
EXPECTED_CHUNKS = 11999

DEFAULT_TOP_K = 5
MAX_TOP_K = 100

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class SemanticSearchEngine:

    def __init__(self):

        self.client = None
        self.model = None

        started = time.perf_counter()

        try:

            self.validate_manifest()

            self.client = QdrantClient(
                path=str(DATABASE_PATH)
            )

            self.validate_collection()

            self.model = SentenceTransformer(
                MODEL_NAME,
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={
                    "use_safetensors": True
                },
            )

            if (
                self.model.get_sentence_embedding_dimension()
                != VECTOR_SIZE
            ):

                raise ValueError(
                    "Embedding model dimension mismatch."
                )

            self.initialisation_ms = (
                time.perf_counter() - started
            ) * 1000

        except BaseException:

            self.close()
            raise

    def validate_manifest(self):

        manifest = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        expected = {
            "collection_name": COLLECTION_NAME,
            "model_name": MODEL_NAME,
            "vector_size": VECTOR_SIZE,
            "distance": "cosine",
            "normalise_embeddings": True,
            "embedding_input": "chunk_text_only",
            "expected_chunks": EXPECTED_CHUNKS,
        }

        for key, value in expected.items():

            if manifest.get(key) != value:

                raise ValueError(
                    f"Manifest configuration mismatch: {key}"
                )

    def validate_collection(self):

        if not self.client.collection_exists(
            COLLECTION_NAME
        ):

            raise ValueError(
                "Enterprise collection does not exist."
            )

        info = self.client.get_collection(
            COLLECTION_NAME
        )

        config = info.config.params.vectors

        if config.size != VECTOR_SIZE:

            raise ValueError(
                "Database vector dimension mismatch."
            )

        if config.distance != models.Distance.COSINE:

            raise ValueError(
                "Database distance metric mismatch."
            )

        count = self.client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        if count != EXPECTED_CHUNKS:

            raise ValueError(
                f"Incomplete enterprise collection: {count}"
            )

    def validate_query(self, query):

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        if not query:

            raise ValueError(
                "Search query cannot be empty."
            )

        prepared_query = QUERY_INSTRUCTION + query

        tokens = self.model.tokenizer.encode(
            prepared_query,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )

        if len(tokens) > self.model.max_seq_length:

            raise ValueError(
                "Query exceeds the embedding model token limit."
            )

        return query, prepared_query, len(tokens)

    def embed_query(self, prepared_query):

        vector = self.model.encode(
            prepared_query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        vector = np.asarray(
            vector,
            dtype=np.float32,
        )

        if vector.shape != (VECTOR_SIZE,):

            raise ValueError(
                "Invalid query vector shape."
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                "Non-finite query vector."
            )

        norm = float(np.linalg.norm(vector))

        if abs(norm - 1.0) > 1e-5:

            raise ValueError(
                "Query vector normalisation failed."
            )

        return vector

    @staticmethod
    def build_filter(
        document_type=None,
        document_id=None,
    ):

        conditions = []

        if document_type:

            conditions.append(
                models.FieldCondition(
                    key="document_type_candidates",
                    match=models.MatchValue(
                        value=document_type
                    ),
                )
            )

        if document_id:

            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    ),
                )
            )

        if not conditions:

            return None

        return models.Filter(
            must=conditions
        )

    def search(
        self,
        query,
        top_k=DEFAULT_TOP_K,
        document_type=None,
        document_id=None,
        score_threshold=None,
    ):

        if self.client is None or self.model is None:

            raise RuntimeError(
                "Search engine is closed."
            )

        if (
            type(top_k) is not int
            or not 1 <= top_k <= MAX_TOP_K
        ):

            raise ValueError(
                f"top_k must be between 1 and {MAX_TOP_K}."
            )

        if score_threshold is not None:

            if (
                isinstance(score_threshold, bool)
                or not isinstance(
                    score_threshold,
                    (int, float),
                )
                or not np.isfinite(score_threshold)
                or not -1.0 <= score_threshold <= 1.0
            ):

                raise ValueError(
                    "Score threshold must be between -1 and 1."
                )

        started = time.perf_counter()

        query, prepared_query, token_count = (
            self.validate_query(query)
        )

        query_filter = self.build_filter(
            document_type=document_type,
            document_id=document_id,
        )

        embedding_started = time.perf_counter()

        vector = self.embed_query(
            prepared_query
        )

        embedding_ms = (
            time.perf_counter() - embedding_started
        ) * 1000

        retrieval_started = time.perf_counter()

        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        retrieval_ms = (
            time.perf_counter() - retrieval_started
        ) * 1000

        results = []

        for rank, point in enumerate(
            response.points,
            start=1,
        ):

            payload = point.payload or {}

            required_fields = (
                "chunk_id",
                "document_id",
                "title",
                "source",
                "file_path",
                "text",
                "chunk_index",
                "character_start",
                "character_end",
                "document_type_candidates",
            )

            for field in required_fields:

                if field not in payload:

                    raise ValueError(
                        f"Missing result field: {field}"
                    )

            score = float(point.score)

            if not np.isfinite(score):

                raise ValueError(
                    "Non-finite similarity score."
                )

            results.append({
                "rank": rank,
                "point_id": str(point.id),
                "score": score,
                "chunk_id": payload["chunk_id"],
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
                "text": payload["text"],
            })

        total_ms = (
            time.perf_counter() - started
        ) * 1000

        return {
            "query": query,
            "query_token_count": token_count,
            "retrieval_strategy": "semantic",
            "collection": COLLECTION_NAME,
            "top_k": top_k,
            "result_count": len(results),
            "unique_document_count": len({
                result["document_id"]
                for result in results
            }),
            "filters": {
                "document_type": document_type,
                "document_id": document_id,
                "score_threshold": score_threshold,
            },
            "latency_ms": {
                "query_embedding": embedding_ms,
                "vector_retrieval": retrieval_ms,
                "total": total_ms,
            },
            "results": results,
        }

    def close(self):

        if self.client is not None:

            self.client.close()
            self.client = None

        self.model = None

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
    print("ENTERPRISE SEMANTIC SEARCH RESULTS")
    print("=" * 60)

    print(f"Query: {response['query']}")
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
            f"Similarity: {result['score']:.6f}"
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

        print("\nRetrieved text:")
        print(result["text"])

    latency = response["latency_ms"]

    print("\n" + "=" * 60)
    print("SEARCH PERFORMANCE")
    print("=" * 60)

    print(
        "Query embedding: "
        f"{latency['query_embedding']:.2f} ms"
    )

    print(
        "Vector retrieval: "
        f"{latency['vector_retrieval']:.2f} ms"
    )

    print(
        "Total search latency: "
        f"{latency['total']:.2f} ms"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Enterprise semantic search engine"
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
        "--score-threshold",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
    )

    args = parser.parse_args()

    if args.json_output and args.query is None:

        parser.error(
            "--json requires --query."
        )

    with SemanticSearchEngine() as engine:

        if not args.json_output:

            print("=" * 60)
            print("ENTERPRISE SEMANTIC SEARCH")
            print("=" * 60)

            print(f"Model: {MODEL_NAME}")
            print(f"Collection: {COLLECTION_NAME}")
            print(f"Indexed chunks: {EXPECTED_CHUNKS:,}")

            print(
                "Initialisation time: "
                f"{engine.initialisation_ms:.2f} ms"
            )

        options = {
            "top_k": args.top_k,
            "document_type": args.document_type,
            "document_id": args.document_id,
            "score_threshold": args.score_threshold,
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

        print("\nInteractive search mode.")
        print("Type 'exit' or 'quit' to stop.")

        while True:

            try:

                query = input("\nSearch query: ").strip()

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
