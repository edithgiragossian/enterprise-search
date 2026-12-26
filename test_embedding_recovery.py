
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient

import embed_documents as pipeline


TEST_CHUNKS = 257
EXPECTED_FIRST_BATCH = 128
TEST_COLLECTION = "embedding_recovery_test"


def require(condition, message):

    if not condition:
        raise AssertionError(message)


def create_test_dataset(path):

    with pipeline.INPUT_FILE.open(
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ][:TEST_CHUNKS]

    require(
        len(records) == TEST_CHUNKS,
        "Insufficient source records.",
    )

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                ) + "\n"
            )

    return records


def read_database(database_path):

    client = QdrantClient(
        path=str(database_path)
    )

    try:

        records = {}
        offset = None

        while True:

            points, offset = client.scroll(
                collection_name=TEST_COLLECTION,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )

            for point in points:

                pid = str(point.id)

                require(
                    pid not in records,
                    f"Duplicate point: {pid}",
                )

                records[pid] = {
                    "payload": point.payload,
                    "vector": np.asarray(
                        point.vector,
                        dtype=np.float32,
                    ),
                }

            if offset is None:
                break

        require(
            client.count(
                collection_name=TEST_COLLECTION,
                exact=True,
            ).count == len(records),
            "Database count mismatch.",
        )

        return records

    finally:

        client.close()


def validate_records(records, expected):

    require(
        set(records) == set(expected),
        "Record identity mismatch.",
    )

    for pid, record in records.items():

        chunk = expected[pid]

        expected_payload = {
            **chunk,
            "embedding_model": pipeline.MODEL_NAME,
            "embedding_dimensions": pipeline.VECTOR_SIZE,
            "embedding_normalised": True,
        }

        require(
            record["payload"] == expected_payload,
            f"Payload mismatch: {pid}",
        )

        vector = record["vector"]

        require(
            vector.shape == (pipeline.VECTOR_SIZE,),
            f"Vector shape mismatch: {pid}",
        )

        require(
            np.isfinite(vector).all(),
            f"Non-finite vector: {pid}",
        )

        require(
            abs(float(np.linalg.norm(vector)) - 1.0)
            <= 1e-5,
            f"Vector normalisation mismatch: {pid}",
        )


def validate_unchanged(before, after):

    require(
        set(before).issubset(after),
        "Previously stored records disappeared.",
    )

    for pid, record in before.items():

        require(
            record["payload"] == after[pid]["payload"],
            f"Existing payload changed: {pid}",
        )

        require(
            np.array_equal(
                record["vector"],
                after[pid]["vector"],
            ),
            f"Existing vector changed: {pid}",
        )


def main():

    print("=" * 60)
    print("EMBEDDING INTERRUPTION AND RECOVERY TEST")
    print("=" * 60)

    with tempfile.TemporaryDirectory(
        prefix="embedding_recovery_"
    ) as temporary_directory:

        root = Path(temporary_directory)

        source_path = root / "test_chunks.jsonl"
        database_path = root / "test_database"
        manifest_path = root / "test_manifest.json"

        records = create_test_dataset(source_path)

        document_count = len({
            record["document_id"]
            for record in records
        })

        expected = {
            pipeline.point_id(record["chunk_id"]): record
            for record in records
        }

        first_batch_expected = {
            pipeline.point_id(record["chunk_id"]): record
            for record in records[:EXPECTED_FIRST_BATCH]
        }

        print(f"Test chunks: {len(records)}")
        print(f"Test documents: {document_count}")
        print("Database isolation: ENABLED")

        with patch.multiple(
            pipeline,
            PROJECT_DIR=root,
            INPUT_FILE=source_path,
            DATABASE_PATH=database_path,
            MANIFEST_PATH=manifest_path,
            COLLECTION_NAME=TEST_COLLECTION,
            EXPECTED_CHUNKS=TEST_CHUNKS,
            EXPECTED_DOCUMENTS=document_count,
            EXPECTED_SOURCE_HASH=pipeline.sha256_file(
                source_path
            ),
            WRITE_BATCH_SIZE=EXPECTED_FIRST_BATCH,
        ):

            model = pipeline.SentenceTransformer(
                pipeline.MODEL_NAME,
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
            )

            original_encode = model.encode
            calls = 0

            def interrupted_encode(*args, **kwargs):

                nonlocal calls

                calls += 1

                if calls == 2:

                    raise KeyboardInterrupt(
                        "Simulated processing interruption."
                    )

                return original_encode(*args, **kwargs)

            print("\nTEST 1: Simulated interruption")

            interrupted = False

            with patch.object(
                pipeline,
                "SentenceTransformer",
                return_value=model,
            ):

                with patch.object(
                    model,
                    "encode",
                    side_effect=interrupted_encode,
                ):

                    try:

                        pipeline.main()

                    except KeyboardInterrupt:

                        interrupted = True

                        print(
                            "Expected interruption captured."
                        )

            require(
                interrupted,
                "Expected interruption did not occur.",
            )

            require(
                calls == 2,
                "Interruption occurred at unexpected stage.",
            )

            before = read_database(database_path)

            validate_records(
                before,
                first_batch_expected,
            )

            print(f"Persisted vectors: {len(before)}")
            print("Partial persistence: PASSED")

            print("\nTEST 2: Resume incomplete indexing")

            with patch.object(
                pipeline,
                "SentenceTransformer",
                return_value=model,
            ):

                with patch.object(
                    model,
                    "encode",
                    wraps=original_encode,
                ) as encode_spy:

                    pipeline.main()

                    resumed_texts = sum(
                        len(call.args[0])
                        for call in encode_spy.call_args_list
                    )

                    require(
                        resumed_texts
                        == TEST_CHUNKS - EXPECTED_FIRST_BATCH,
                        "Incorrect number of regenerated embeddings.",
                    )

            after = read_database(database_path)

            validate_records(after, expected)
            validate_unchanged(before, after)

            print(f"Resumed embeddings: {resumed_texts}")
            print(f"Final vectors: {len(after)}")
            print("Existing vectors unchanged: PASSED")
            print("Recovery validation: PASSED")

            print("\nTEST 3: Completed pipeline rerun")

            with patch.object(
                pipeline,
                "SentenceTransformer",
                side_effect=AssertionError(
                    "Completed pipeline attempted model loading."
                ),
            ):

                pipeline.main()

            final = read_database(database_path)

            validate_records(final, expected)
            validate_unchanged(after, final)

            print("No unnecessary model loading: PASSED")
            print("No duplicate records: PASSED")
            print("Completed-run idempotency: PASSED")

    print("\n" + "=" * 60)
    print("RECOVERY TEST SUMMARY")
    print("=" * 60)

    print("Interrupted batch recovery: PASSED")
    print("Previously stored vectors preserved: PASSED")
    print("Final record integrity: PASSED")
    print("Completed-run idempotency: PASSED")
    print("Temporary database cleanup: PASSED")
    print("ALL RECOVERY TESTS: PASSED")


if __name__ == "__main__":
    main()
