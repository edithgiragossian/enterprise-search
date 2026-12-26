
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# Configuration

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data/processed/chunks/fixed_v2_B.jsonl"
DATABASE_PATH = PROJECT_DIR / "qdrant_storage"
MANIFEST_PATH = (
    PROJECT_DIR
    / "data/processed/embedding_manifest_fixed_v2_B.json"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "enterprise_fixed_v2_b"

VECTOR_SIZE = 384
MODEL_BATCH_SIZE = 8
WRITE_BATCH_SIZE = 128
EXPECTED_CHUNKS = 11999
EXPECTED_DOCUMENTS = 1000

EXPECTED_SOURCE_HASH = (
    "e9aa55142199ddb539d6217a72612d6cc7"
    "d995efc4189d64ae675c4ad7a85493"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def point_id(chunk_id):
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"enterprise-search:{chunk_id}",
        )
    )


# Source validation

def load_chunks():

    require(
        sha256_file(INPUT_FILE) == EXPECTED_SOURCE_HASH,
        "Baseline dataset fingerprint mismatch.",
    )

    with INPUT_FILE.open(encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    require(
        len(chunks) == EXPECTED_CHUNKS,
        "Unexpected chunk count.",
    )

    chunk_ids = set()
    document_ids = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        require(
            chunk_id not in chunk_ids,
            f"Duplicate chunk: {chunk_id}",
        )

        require(
            bool(chunk["text"].strip()),
            f"Empty chunk: {chunk_id}",
        )

        require(
            sha256_text(chunk["text"]) == chunk["chunk_sha256"],
            f"Chunk hash mismatch: {chunk_id}",
        )

        require(
            chunk["chunking_strategy"] == "fixed_token"
            and chunk["normalisation_version"] == "v2"
            and chunk["configuration"] == "B",
            f"Invalid configuration: {chunk_id}",
        )

        require(
            0 < chunk["model_token_count"] <= 512,
            f"Invalid token count: {chunk_id}",
        )

        chunk_ids.add(chunk_id)
        document_ids.add(chunk["document_id"])

    require(
        len(document_ids) == EXPECTED_DOCUMENTS,
        "Unexpected document count.",
    )

    require(
        len({point_id(cid) for cid in chunk_ids}) == len(chunks),
        "Generated point IDs are not unique.",
    )

    return chunks


# Configuration fingerprint

def build_manifest():

    return {
        "schema_version": 1,
        "collection_name": COLLECTION_NAME,
        "model_name": MODEL_NAME,
        "vector_size": VECTOR_SIZE,
        "distance": "cosine",
        "normalise_embeddings": True,
        "embedding_input": "chunk_text_only",
        "source_file": str(INPUT_FILE.relative_to(PROJECT_DIR)),
        "source_sha256": sha256_file(INPUT_FILE),
        "expected_chunks": EXPECTED_CHUNKS,
        "expected_documents": EXPECTED_DOCUMENTS,
        "point_id_strategy": "uuid5_namespace_url",
    }


# Database initialisation

def initialise_collection(client, manifest):

    exists = client.collection_exists(COLLECTION_NAME)

    if MANIFEST_PATH.exists():

        existing_manifest = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

        require(
            existing_manifest == manifest,
            "Embedding manifest mismatch. Aborting safely.",
        )

    elif exists:

        raise ValueError(
            "Collection exists without a matching manifest."
        )

    else:

        temporary_path = MANIFEST_PATH.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(manifest, indent=4, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        temporary_path.replace(MANIFEST_PATH)

    if not exists:

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

        print("Created enterprise collection.")

    else:

        print("Existing enterprise collection found.")

    config = client.get_collection(
        COLLECTION_NAME
    ).config.params.vectors

    require(
        config.size == VECTOR_SIZE
        and config.distance == models.Distance.COSINE,
        "Database vector configuration mismatch.",
    )


# Resume and identity validation

def get_existing_points(client, expected):

    existing = set()
    offset = None

    while True:

        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=[
                "chunk_id",
                "chunk_sha256",
                "document_id",
                "embedding_model",
            ],
            with_vectors=False,
        )

        for point in points:

            pid = str(point.id)

            require(
                pid in expected,
                f"Unexpected database point: {pid}",
            )

            chunk = expected[pid]
            payload = point.payload or {}

            require(
                payload.get("chunk_id") == chunk["chunk_id"]
                and payload.get("chunk_sha256") == chunk["chunk_sha256"]
                and payload.get("document_id") == chunk["document_id"]
                and payload.get("embedding_model") == MODEL_NAME,
                f"Existing payload mismatch: {pid}",
            )

            existing.add(pid)

        if offset is None:
            break

    return existing


# Numerical vector validation

def validate_vectors(vectors, count):

    require(
        vectors.shape == (count, VECTOR_SIZE),
        f"Unexpected vector shape: {vectors.shape}",
    )

    require(
        vectors.dtype == np.float32,
        "Unexpected vector data type.",
    )

    require(
        np.isfinite(vectors).all(),
        "Non-finite vector values detected.",
    )

    require(
        np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=1e-5,
        ),
        "Vector normalisation failed.",
    )


def validate_database_count(client, expected):

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count

    require(
        count == EXPECTED_CHUNKS,
        f"Database count mismatch: {count}",
    )

    require(
        get_existing_points(client, expected) == set(expected),
        "Final database identity validation failed.",
    )

    return count


# Main embedding pipeline

def main():

    print("=" * 60)
    print("ENTERPRISE EMBEDDING AND INDEXING")
    print("=" * 60)

    chunks = load_chunks()
    manifest = build_manifest()

    expected = {
        point_id(chunk["chunk_id"]): chunk
        for chunk in chunks
    }

    print(f"Source chunks: {len(chunks):,}")
    print(f"Source documents: {EXPECTED_DOCUMENTS:,}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Model batch size: {MODEL_BATCH_SIZE}")
    print(f"Database write batch: {WRITE_BATCH_SIZE}")
    print("Source validation: PASSED")

    client = QdrantClient(path=str(DATABASE_PATH))

    try:

        initialise_collection(client, manifest)

        existing = get_existing_points(client, expected)

        pending = [
            chunk for chunk in chunks
            if point_id(chunk["chunk_id"]) not in existing
        ]

        print(f"Already indexed: {len(existing):,}")
        print(f"Pending chunks: {len(pending):,}")

        if not pending:

            validate_database_count(client, expected)

            print("All chunks are already indexed.")
            print("Resume check: PASSED")
            return

        print("Loading cached embedding model...")

        model = SentenceTransformer(
            MODEL_NAME,
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )

        require(
            model.get_sentence_embedding_dimension() == VECTOR_SIZE,
            "Embedding model dimension mismatch.",
        )

        require(
            model.max_seq_length >= max(
                chunk["model_token_count"] for chunk in chunks
            ),
            "Model sequence limit is too small.",
        )

        print("Model loaded successfully.")

        started = time.perf_counter()

        embedding_seconds = 0.0
        indexing_seconds = 0.0
        processed = 0

        for start in range(0, len(pending), WRITE_BATCH_SIZE):

            batch = pending[start:start + WRITE_BATCH_SIZE]

            texts = [chunk["text"] for chunk in batch]

            timer = time.perf_counter()

            vectors = model.encode(
                texts,
                batch_size=MODEL_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            vectors = np.asarray(vectors, dtype=np.float32)

            validate_vectors(vectors, len(batch))

            embedding_seconds += time.perf_counter() - timer

            timer = time.perf_counter()

            points = [
                models.PointStruct(
                    id=point_id(chunk["chunk_id"]),
                    vector=vector.tolist(),
                    payload={
                        **chunk,
                        "embedding_model": MODEL_NAME,
                        "embedding_dimensions": VECTOR_SIZE,
                        "embedding_normalised": True,
                    },
                )
                for chunk, vector in zip(batch, vectors)
            ]

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )

            indexing_seconds += time.perf_counter() - timer

            processed += len(batch)

            elapsed = time.perf_counter() - started
            speed = processed / elapsed
            eta = (len(pending) - processed) / speed
            total = len(existing) + processed

            print(
                f"Indexed {total:,}/{EXPECTED_CHUNKS:,}"
                f" ({total / EXPECTED_CHUNKS:.1%})"
                f" | {speed:.2f} chunks/sec"
                f" | ETA: {eta / 60:.2f} min",
                flush=True,
            )

        elapsed = time.perf_counter() - started

        count = validate_database_count(client, expected)

        print("\n" + "=" * 60)
        print("EMBEDDING PIPELINE SUMMARY")
        print("=" * 60)

        print(f"New vectors indexed: {processed:,}")
        print(f"Total indexed vectors: {count:,}")
        print(f"Vector dimensions: {VECTOR_SIZE}")
        print(f"Embedding time: {embedding_seconds:.2f} sec")
        print(f"Indexing time: {indexing_seconds:.2f} sec")
        print(f"Total processing time: {elapsed:.2f} sec")
        print(f"Total processing time: {elapsed / 60:.2f} min")
        print(f"Overall throughput: {processed / elapsed:.2f} chunks/sec")

        print("Point identity validation: PASSED")
        print("Database count validation: PASSED")
        print("PIPELINE COMPLETED SUCCESSFULLY")

    finally:

        client.close()


if __name__ == "__main__":
    main()
