
import hashlib
import json
import random
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# Configuration

PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    PROJECT_DIR / "data/processed/chunks/fixed_v2_B.jsonl"
)

MANIFEST_FILE = (
    PROJECT_DIR
    / "data/processed/embedding_manifest_fixed_v2_B.json"
)

DATABASE_PATH = PROJECT_DIR / "qdrant_storage"

COLLECTION_NAME = "enterprise_fixed_v2_b"
ORIGINAL_COLLECTION = "enterprise_documents"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

EXPECTED_CHUNKS = 11999
EXPECTED_DOCUMENTS = 1000
VECTOR_SIZE = 384

SCROLL_BATCH_SIZE = 256
SAMPLE_SIZE = 32
RANDOM_SEED = 42

NORM_TOLERANCE = 1e-5
MINIMUM_SAMPLE_SIMILARITY = 0.9999

EXPECTED_SOURCE_HASH = (
    "e9aa55142199ddb539d6217a72612d6cc7"
    "d995efc4189d64ae675c4ad7a85493"
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def expected_point_id(chunk_id):

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"enterprise-search:{chunk_id}",
        )
    )


def load_expected_records():

    require(
        sha256_file(SOURCE_FILE) == EXPECTED_SOURCE_HASH,
        "Source fingerprint mismatch.",
    )

    records = {}

    with SOURCE_FILE.open(encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            pid = expected_point_id(chunk["chunk_id"])

            require(
                pid not in records,
                f"Duplicate source identity: {pid}",
            )

            require(
                sha256_text(chunk["text"])
                == chunk["chunk_sha256"],
                f"Source text hash mismatch: {pid}",
            )

            records[pid] = chunk

    require(
        len(records) == EXPECTED_CHUNKS,
        "Unexpected source record count.",
    )

    require(
        len({
            chunk["document_id"]
            for chunk in records.values()
        }) == EXPECTED_DOCUMENTS,
        "Unexpected source document count.",
    )

    return records


def validate_manifest():

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8")
    )

    expected = {
        "schema_version": 1,
        "collection_name": COLLECTION_NAME,
        "model_name": MODEL_NAME,
        "vector_size": VECTOR_SIZE,
        "distance": "cosine",
        "normalise_embeddings": True,
        "embedding_input": "chunk_text_only",
        "source_file": str(
            SOURCE_FILE.relative_to(PROJECT_DIR)
        ),
        "source_sha256": EXPECTED_SOURCE_HASH,
        "expected_chunks": EXPECTED_CHUNKS,
        "expected_documents": EXPECTED_DOCUMENTS,
        "point_id_strategy": "uuid5_namespace_url",
    }

    require(
        manifest == expected,
        "Embedding manifest mismatch.",
    )

    print("Manifest validation: PASSED")


def validate_collection(client):

    require(
        client.collection_exists(COLLECTION_NAME),
        "Enterprise collection missing.",
    )

    info = client.get_collection(COLLECTION_NAME)

    config = info.config.params.vectors

    require(
        config.size == VECTOR_SIZE,
        "Incorrect vector dimensions.",
    )

    require(
        config.distance == models.Distance.COSINE,
        "Incorrect distance metric.",
    )

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count

    require(
        count == EXPECTED_CHUNKS,
        f"Incorrect collection count: {count}",
    )

    print("Collection configuration: PASSED")
    print(f"Exact collection count: {count:,}")


def validate_stored_records(client, expected):

    seen = set()
    document_counts = Counter()

    minimum_norm = float("inf")
    maximum_norm = 0.0

    offset = None

    while True:

        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )

        for point in points:

            pid = str(point.id)

            require(
                pid in expected,
                f"Unexpected database identity: {pid}",
            )

            require(
                pid not in seen,
                f"Duplicate database identity: {pid}",
            )

            source = expected[pid]

            expected_payload = {
                **source,
                "embedding_model": MODEL_NAME,
                "embedding_dimensions": VECTOR_SIZE,
                "embedding_normalised": True,
            }

            require(
                point.payload == expected_payload,
                f"Payload mismatch: {pid}",
            )

            require(
                sha256_text(point.payload["text"])
                == source["chunk_sha256"],
                f"Stored text hash mismatch: {pid}",
            )

            vector = np.asarray(
                point.vector,
                dtype=np.float32,
            )

            require(
                vector.shape == (VECTOR_SIZE,),
                f"Invalid vector shape: {pid}",
            )

            require(
                np.isfinite(vector).all(),
                f"Non-finite vector: {pid}",
            )

            norm = float(np.linalg.norm(vector))

            require(
                abs(norm - 1.0) <= NORM_TOLERANCE,
                f"Invalid vector norm: {pid}",
            )

            minimum_norm = min(minimum_norm, norm)
            maximum_norm = max(maximum_norm, norm)

            document_counts[source["document_id"]] += 1

            seen.add(pid)

        if offset is None:
            break

    require(
        seen == set(expected),
        "Database identity coverage mismatch.",
    )

    expected_document_counts = Counter(
        chunk["document_id"]
        for chunk in expected.values()
    )

    require(
        document_counts == expected_document_counts,
        "Document-level chunk coverage mismatch.",
    )

    print(f"Stored records validated: {len(seen):,}")
    print(f"Documents represented: {len(document_counts):,}")

    print(f"Minimum vector norm: {minimum_norm:.8f}")
    print(f"Maximum vector norm: {maximum_norm:.8f}")

    print("Complete payload integrity: PASSED")
    print("Stored vector integrity: PASSED")
    print("Document coverage: PASSED")


def validate_sample_embeddings(client, expected):

    rng = random.Random(RANDOM_SEED)

    sample_ids = rng.sample(
        sorted(expected),
        SAMPLE_SIZE,
    )

    points = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=sample_ids,
        with_payload=False,
        with_vectors=True,
    )

    stored = {
        str(point.id): np.asarray(
            point.vector,
            dtype=np.float32,
        )
        for point in points
    }

    require(
        set(stored) == set(sample_ids),
        "Sample retrieval incomplete.",
    )

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )

    require(
        model.get_sentence_embedding_dimension()
        == VECTOR_SIZE,
        "Model dimension mismatch.",
    )

    texts = [
        expected[pid]["text"]
        for pid in sample_ids
    ]

    regenerated = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    regenerated = np.asarray(
        regenerated,
        dtype=np.float32,
    )

    require(
        regenerated.shape == (SAMPLE_SIZE, VECTOR_SIZE),
        "Regenerated vector shape mismatch.",
    )

    require(
        np.isfinite(regenerated).all(),
        "Non-finite regenerated vectors.",
    )

    similarities = []

    for pid, vector in zip(sample_ids, regenerated):

        original = stored[pid]

        similarity = float(
            np.dot(original, vector)
            / (
                np.linalg.norm(original)
                * np.linalg.norm(vector)
            )
        )

        require(
            np.isfinite(similarity)
            and similarity >= MINIMUM_SAMPLE_SIMILARITY,
            f"Embedding reproducibility failed: {pid}",
        )

        similarities.append(similarity)

    print(f"Sample embeddings regenerated: {SAMPLE_SIZE}")
    print(f"Minimum similarity: {min(similarities):.8f}")
    print(f"Mean similarity: {np.mean(similarities):.8f}")
    print(f"Maximum similarity: {max(similarities):.8f}")

    print("Sample embedding reproducibility: PASSED")


def validate_original_collection(client):

    require(
        client.collection_exists(ORIGINAL_COLLECTION),
        "Original prototype collection missing.",
    )

    count = client.count(
        collection_name=ORIGINAL_COLLECTION,
        exact=True,
    ).count

    require(
        count == 5,
        "Original prototype collection count changed.",
    )

    print(f"Original prototype vectors: {count}")
    print("Original collection count: PASSED")


def main():

    started = time.perf_counter()

    print("=" * 60)
    print("INDEPENDENT EMBEDDING DATABASE VALIDATION")
    print("=" * 60)

    expected = load_expected_records()

    print("Source dataset validation: PASSED")

    validate_manifest()

    client = QdrantClient(
        path=str(DATABASE_PATH)
    )

    try:

        validate_collection(client)

        validate_stored_records(
            client,
            expected,
        )

        validate_sample_embeddings(
            client,
            expected,
        )

        validate_original_collection(client)

    finally:

        client.close()

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total records validated: {EXPECTED_CHUNKS:,}")
    print(f"Vector dimensions: {VECTOR_SIZE}")
    print(f"Documents represented: {EXPECTED_DOCUMENTS:,}")
    print(f"Reproducibility sample: {SAMPLE_SIZE}")
    print(f"Validation duration: {elapsed:.2f} seconds")

    print("ALL INDEPENDENT VALIDATION CHECKS: PASSED")


if __name__ == "__main__":
    main()
