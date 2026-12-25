
import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer


# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROCESSED_DIR / "chunks"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_MODEL_TOKENS = 512
EXPECTED_DOCUMENTS = 1000

INPUT_FILES = {
    "v1": PROCESSED_DIR / "enriched_documents_v1.jsonl",
    "v2": PROCESSED_DIR / "enriched_documents_v2.jsonl",
}

CONFIGURATIONS = {
    "A": {"chunk_size": 128, "overlap": 32},
    "B": {"chunk_size": 256, "overlap": 50},
    "C": {"chunk_size": 384, "overlap": 64},
    "D": {"chunk_size": 480, "overlap": 64},
}


# ============================================================
# Command-line arguments
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Token-aware enterprise document chunking"
    )

    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v1",
    )

    parser.add_argument(
        "--config",
        choices=list(CONFIGURATIONS),
        default="B",
    )

    return parser.parse_args()


# ============================================================
# Utility functions
# ============================================================

def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_documents(input_file):
    documents = []
    seen_ids = set()

    with input_file.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            document = json.loads(line)
            document_id = document["document_id"]

            if document_id in seen_ids:
                raise ValueError(
                    f"Duplicate document ID: {document_id}"
                )

            if not document["text"].strip():
                raise ValueError(
                    f"Empty document: {document_id}"
                )

            if sha256_text(document["text"]) != document["normalised_sha256"]:
                raise ValueError(
                    f"Content hash mismatch: {document_id}"
                )

            seen_ids.add(document_id)
            documents.append(document)

    if len(documents) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENTS} documents, "
            f"found {len(documents)}"
        )

    return sorted(
        documents,
        key=lambda document: document["document_id"],
    )


# ============================================================
# Deterministic chunk identity
# ============================================================

def create_chunk_id(
    document_id,
    version,
    configuration,
    document_hash,
    token_start,
    token_end,
):
    identity = (
        f"fixed_token_v1|{document_id}|{version}|"
        f"{configuration}|{document_hash}|"
        f"{token_start}|{token_end}"
    )

    return sha256_text(identity)


# ============================================================
# Token-aware sliding window chunking
# ============================================================

def chunk_document(
    document,
    tokenizer,
    version,
    configuration,
    chunk_size,
    overlap,
):
    text = document["text"]

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    total_tokens = len(token_ids)

    if total_tokens == 0:
        raise ValueError(
            f"No tokens found: {document['document_id']}"
        )

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    chunks = []
    token_start = 0
    chunk_index = 0

    while token_start < total_tokens:
        token_end = min(
            token_start + chunk_size,
            total_tokens,
        )

        while True:
            character_start = (
                0 if token_start == 0
                else offsets[token_start][0]
            )

            character_end = (
                len(text) if token_end == total_tokens
                else offsets[token_end][0]
            )

            chunk_text = text[
                character_start:character_end
            ]

            content_token_count = len(
                tokenizer.encode(
                    chunk_text,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False,
                )
            )

            model_token_count = len(
                tokenizer.encode(
                    chunk_text,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )
            )

            if (
                content_token_count <= chunk_size
                and model_token_count <= MAX_MODEL_TOKENS
            ):
                break

            token_end -= 1

            if token_end <= token_start:
                raise ValueError(
                    "Unable to create a valid chunk"
                )

        if not chunk_text.strip():
            raise ValueError("Empty chunk generated")

        chunk = {
            "chunk_id": create_chunk_id(
                document["document_id"],
                version,
                configuration,
                document["normalised_sha256"],
                token_start,
                token_end,
            ),
            "document_id": document["document_id"],
            "source": document["source"],
            "file_path": document["file_path"],
            "title": document["title"],
            "file_type": document["file_type"],
            "document_type_candidates": document[
                "document_type_candidates"
            ],
            "normalisation_version": version,
            "chunking_strategy": "fixed_token",
            "chunking_schema_version": 1,
            "configuration": configuration,
            "chunk_index": chunk_index,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "token_start": token_start,
            "token_end": token_end,
            "character_start": character_start,
            "character_end": character_end,
            "content_token_count": content_token_count,
            "model_token_count": model_token_count,
            "document_sha256": document["normalised_sha256"],
            "chunk_sha256": sha256_text(chunk_text),
            "text": chunk_text,
        }

        chunks.append(chunk)

        if token_end == total_tokens:
            break

        next_start = token_end - overlap

        if next_start <= token_start:
            raise ValueError(
                "Chunking window failed to advance"
            )

        token_start = next_start
        chunk_index += 1

    # Record the total number of chunks for this document.

    for chunk in chunks:
        chunk["document_chunk_count"] = len(chunks)

    # Validate complete source coverage.

    if chunks[0]["character_start"] != 0:
        raise ValueError("Missing document beginning")

    if chunks[-1]["character_end"] != len(text):
        raise ValueError("Missing document ending")

    for previous, current in zip(chunks, chunks[1:]):
        if current["character_start"] > previous["character_end"]:
            raise ValueError("Gap between chunks")

        if previous["token_end"] - current["token_start"] != overlap:
            raise ValueError("Unexpected token overlap")

    return chunks


# ============================================================
# Chunk validation
# ============================================================

def validate_chunk(chunk, document):
    expected_text = document["text"][
        chunk["character_start"]:
        chunk["character_end"]
    ]

    if chunk["text"] != expected_text:
        raise ValueError("Chunk source text mismatch")

    if chunk["document_id"] != document["document_id"]:
        raise ValueError("Document identity mismatch")

    if sha256_text(chunk["text"]) != chunk["chunk_sha256"]:
        raise ValueError("Chunk hash mismatch")

    if chunk["model_token_count"] > MAX_MODEL_TOKENS:
        raise ValueError("Model token limit exceeded")

    if chunk["content_token_count"] > chunk["chunk_size"]:
        raise ValueError("Content token budget exceeded")


# ============================================================
# Main processing pipeline
# ============================================================

def main():
    args = parse_arguments()

    version = args.version
    configuration = args.config

    settings = CONFIGURATIONS[configuration]

    chunk_size = settings["chunk_size"]
    overlap = settings["overlap"]

    input_file = INPUT_FILES[version]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = OUTPUT_DIR / (
        f"fixed_{version}_{configuration}.jsonl"
    )

    temporary_file = output_file.with_suffix(".tmp")

    print("=" * 60)
    print("ENTERPRISE TOKEN-AWARE CHUNKING")
    print("=" * 60)

    print(f"Dataset version: {version}")
    print(f"Configuration: {configuration}")
    print(f"Chunk size: {chunk_size}")
    print(f"Overlap: {overlap}")
    print(f"Maximum model tokens: {MAX_MODEL_TOKENS}")

    print("\nLoading local tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for offset mapping"
        )

    start_time = time.perf_counter()

    documents = load_documents(input_file)

    print(f"Documents loaded: {len(documents):,}")

    chunk_ids = set()
    content_token_counts = []
    model_token_counts = []
    document_chunk_counts = []

    total_chunks = 0

    try:
        with temporary_file.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as output:

            for index, document in enumerate(
                documents,
                start=1,
            ):
                chunks = chunk_document(
                    document,
                    tokenizer,
                    version,
                    configuration,
                    chunk_size,
                    overlap,
                )

                document_chunk_counts.append(len(chunks))

                for chunk in chunks:
                    validate_chunk(chunk, document)

                    chunk_id = chunk["chunk_id"]

                    if chunk_id in chunk_ids:
                        raise ValueError(
                            f"Duplicate chunk ID: {chunk_id}"
                        )

                    chunk_ids.add(chunk_id)

                    content_token_counts.append(
                        chunk["content_token_count"]
                    )

                    model_token_counts.append(
                        chunk["model_token_count"]
                    )

                    output.write(
                        json.dumps(
                            chunk,
                            ensure_ascii=False,
                            sort_keys=True,
                        ) + "\n"
                    )

                    total_chunks += 1

                if index % 100 == 0:
                    print(
                        f"Processed {index:,}/"
                        f"{len(documents):,} documents"
                    )

        temporary_file.replace(output_file)

    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    elapsed = time.perf_counter() - start_time

    file_hash = hashlib.sha256(
        output_file.read_bytes()
    ).hexdigest()

    file_size = output_file.stat().st_size

    print("\n" + "=" * 60)
    print("CHUNKING RESULTS")
    print("=" * 60)

    print(f"Documents processed: {len(documents):,}")
    print(f"Total chunks: {total_chunks:,}")
    print(f"Unique chunk IDs: {len(chunk_ids):,}")

    print(
        f"Average chunks per document: "
        f"{mean(document_chunk_counts):.2f}"
    )

    print(
        f"Maximum chunks per document: "
        f"{max(document_chunk_counts)}"
    )

    print(
        f"Minimum content tokens: "
        f"{min(content_token_counts)}"
    )

    print(
        f"Maximum content tokens: "
        f"{max(content_token_counts)}"
    )

    print(
        f"Average content tokens: "
        f"{mean(content_token_counts):.2f}"
    )

    print(
        f"Median content tokens: "
        f"{median(content_token_counts):.2f}"
    )

    print(
        f"Maximum model input tokens: "
        f"{max(model_token_counts)}"
    )

    print(
        f"Total content tokens across chunks: "
        f"{sum(content_token_counts):,}"
    )

    print(f"Processing time: {elapsed:.2f} seconds")

    print(
        f"Throughput: "
        f"{total_chunks / elapsed:,.2f} chunks/second"
    )

    print(
        f"Output size: "
        f"{file_size / (1024 ** 2):.2f} MiB"
    )

    print(f"Output file: {output_file.relative_to(PROJECT_DIR)}")
    print(f"SHA-256: {file_hash}")

    print("\nValidation: PASSED")
    print("Chunking completed successfully.")


if __name__ == "__main__":
    main()
