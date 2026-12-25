
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROCESSED_DIR / "chunks"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_MODEL_TOKENS = 512
EXPECTED_DOCUMENTS = 1000

CONFIGURATIONS = {
    "A": (128, 32),
    "B": (256, 50),
    "C": (384, 64),
    "D": (480, 64),
}

SEPARATORS = [
    ("paragraph", re.compile(r"\n[ \t]*\n+")),
    ("line", re.compile(r"\n")),
    ("sentence", re.compile(r"(?<=[.!?])\s+")),
    ("word", re.compile(r"\s+")),
]


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_count(tokenizer, text, special=False):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=special,
            truncation=False,
            verbose=False,
        )
    )


def fits(tokenizer, text, budget):
    return (
        token_count(tokenizer, text) <= budget
        and token_count(tokenizer, text, special=True)
        <= MAX_MODEL_TOKENS
    )


def load_documents(version):
    path = PROCESSED_DIR / f"enriched_documents_{version}.jsonl"

    with path.open(encoding="utf-8") as file:
        documents = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    ids = set()

    for doc in documents:
        doc_id = doc["document_id"]

        if doc_id in ids:
            raise ValueError(f"Duplicate document: {doc_id}")

        if not doc["text"].strip():
            raise ValueError(f"Empty document: {doc_id}")

        if sha256_text(doc["text"]) != doc["normalised_sha256"]:
            raise ValueError(f"Invalid source hash: {doc_id}")

        ids.add(doc_id)

    if len(documents) != EXPECTED_DOCUMENTS:
        raise ValueError("Unexpected document count")

    return sorted(documents, key=lambda doc: doc["document_id"])


def recursive_split(text, start, end, tokenizer, budget, level=0):
    segment = text[start:end]

    if fits(tokenizer, segment, budget):
        return [(start, end)]

    if level < len(SEPARATORS):
        _, pattern = SEPARATORS[level]

        boundaries = [
            start + match.end()
            for match in pattern.finditer(segment)
            if match.end() < len(segment)
        ]

        if not boundaries:
            return recursive_split(
                text, start, end, tokenizer, budget, level + 1
            )

        positions = [start] + boundaries + [end]
        spans = []

        for left, right in zip(positions, positions[1:]):
            spans.extend(
                recursive_split(
                    text,
                    left,
                    right,
                    tokenizer,
                    budget,
                    level + 1,
                )
            )

        return spans

    # Token-aware fallback for oversized individual segments.
    spans = []
    cursor = start

    while cursor < end:
        remaining = text[cursor:end]

        if fits(tokenizer, remaining, budget):
            spans.append((cursor, end))
            break

        encoded = tokenizer(
            remaining,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]
        cut = min(budget, len(offsets) - 1)

        while cut > 0:
            boundary = cursor + offsets[cut][0]

            if boundary > cursor and fits(
                tokenizer, text[cursor:boundary], budget
            ):
                break

            cut -= 1

        if cut == 0:
            boundary = cursor + 1

            if not fits(
                tokenizer, text[cursor:boundary], budget
            ):
                raise ValueError("Token fallback failed")

        spans.append((cursor, boundary))
        cursor = boundary

    return spans


def pack_segments(text, spans, tokenizer, budget, overlap):
    packed = []

    start, end = spans[0]

    for next_start, next_end in spans[1:]:
        if next_start != end:
            raise ValueError("Non-contiguous source segments")

        if fits(tokenizer, text[start:next_end], budget):
            end = next_end
            continue

        packed.append((start, end))

        # Find a suffix of the previous chunk for overlap.
        previous_text = text[start:end]

        encoded = tokenizer(
            previous_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]

        overlap_tokens = min(
            overlap,
            max(0, len(offsets) - 1),
        )

        new_start = end

        while overlap_tokens > 0:
            candidate = (
                start + offsets[-overlap_tokens][0]
            )

            if (
                candidate > start
                and token_count(
                    tokenizer, text[candidate:end]
                ) <= overlap
                and fits(
                    tokenizer,
                    text[candidate:next_end],
                    budget,
                )
            ):
                new_start = candidate
                break

            overlap_tokens -= 1

        start = new_start
        end = next_end

    packed.append((start, end))

    return packed


def chunk_document(doc, tokenizer, version, config):
    budget, overlap = CONFIGURATIONS[config]
    text = doc["text"]

    spans = recursive_split(
        text,
        0,
        len(text),
        tokenizer,
        budget,
    )

    packed = pack_segments(
        text,
        spans,
        tokenizer,
        budget,
        overlap,
    )

    chunks = []

    for index, (start, end) in enumerate(packed):
        content = text[start:end]

        content_tokens = token_count(tokenizer, content)
        model_tokens = token_count(
            tokenizer, content, special=True
        )

        identity = (
            f"recursive_v1|{doc['document_id']}|"
            f"{version}|{config}|"
            f"{doc['normalised_sha256']}|{start}|{end}"
        )

        chunk = {
            "chunk_id": sha256_text(identity),
            "document_id": doc["document_id"],
            "source": doc["source"],
            "file_path": doc["file_path"],
            "title": doc["title"],
            "file_type": doc["file_type"],
            "document_type_candidates":
                doc["document_type_candidates"],
            "normalisation_version": version,
            "chunking_strategy": "recursive",
            "chunking_schema_version": 1,
            "configuration": config,
            "chunk_index": index,
            "chunk_size": budget,
            "overlap": overlap,
            "character_start": start,
            "character_end": end,
            "content_token_count": content_tokens,
            "model_token_count": model_tokens,
            "document_sha256": doc["normalised_sha256"],
            "chunk_sha256": sha256_text(content),
            "text": content,
            "document_chunk_count": len(packed),
        }

        if content_tokens > budget:
            raise ValueError("Content token limit exceeded")

        if model_tokens > MAX_MODEL_TOKENS:
            raise ValueError("Model token limit exceeded")

        if start >= end:
            raise ValueError("Invalid character boundaries")

        chunks.append(chunk)

    validate_document_chunks(text, chunks, tokenizer, overlap)

    return chunks


def validate_document_chunks(text, chunks, tokenizer, overlap):
    if not chunks:
        raise ValueError("No chunks generated")

    if chunks[0]["character_start"] != 0:
        raise ValueError("Missing document beginning")

    if chunks[-1]["character_end"] != len(text):
        raise ValueError("Missing document ending")

    previous = None

    for chunk in chunks:
        start = chunk["character_start"]
        end = chunk["character_end"]

        if chunk["text"] != text[start:end]:
            raise ValueError("Source text mismatch")

        if sha256_text(chunk["text"]) != chunk["chunk_sha256"]:
            raise ValueError("Chunk hash mismatch")

        if previous is not None:
            previous_end = previous["character_end"]

            if start > previous_end:
                raise ValueError("Gap between chunks")

            if end <= previous_end:
                raise ValueError("Chunk does not advance")

            if start <= previous["character_start"]:
                raise ValueError("Invalid chunk progression")

            actual_overlap = token_count(
                tokenizer, text[start:previous_end]
            )

            if actual_overlap > overlap:
                raise ValueError("Overlap budget exceeded")

        previous = chunk


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v2",
    )

    parser.add_argument(
        "--config",
        choices=CONFIGURATIONS,
        default="B",
    )

    args = parser.parse_args()
    budget, overlap = CONFIGURATIONS[args.config]

    print("=" * 60)
    print("ENTERPRISE RECURSIVE CHUNKING")
    print("=" * 60)
    print(f"Dataset version: {args.version}")
    print(f"Configuration: {args.config}")
    print(f"Chunk size: {budget}")
    print(f"Maximum overlap: {overlap}")
    print("Loading local tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )

    started = time.perf_counter()
    documents = load_documents(args.version)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / (
        f"recursive_{args.version}_{args.config}.jsonl"
    )

    temporary = output.with_suffix(".jsonl.tmp")

    chunk_ids = set()
    content_counts = []
    model_counts = []
    document_counts = []

    try:
        with temporary.open(
            "w", encoding="utf-8", newline="\n"
        ) as file:

            for index, doc in enumerate(documents, start=1):
                chunks = chunk_document(
                    doc,
                    tokenizer,
                    args.version,
                    args.config,
                )

                document_counts.append(len(chunks))

                for chunk in chunks:
                    chunk_id = chunk["chunk_id"]

                    if chunk_id in chunk_ids:
                        raise ValueError("Duplicate chunk ID")

                    chunk_ids.add(chunk_id)

                    content_counts.append(
                        chunk["content_token_count"]
                    )

                    model_counts.append(
                        chunk["model_token_count"]
                    )

                    file.write(
                        json.dumps(
                            chunk,
                            ensure_ascii=False,
                            sort_keys=True,
                        ) + "\n"
                    )

                if index % 100 == 0:
                    print(
                        f"Processed {index:,}/"
                        f"{len(documents):,} documents"
                    )

        temporary.replace(output)

    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    duration = time.perf_counter() - started

    fingerprint = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    print("=" * 60)
    print("RECURSIVE CHUNKING RESULTS")
    print("=" * 60)

    print(f"Documents processed: {len(documents):,}")
    print(f"Total chunks: {len(chunk_ids):,}")
    print(f"Unique chunk IDs: {len(chunk_ids):,}")

    print(
        f"Average chunks per document: "
        f"{mean(document_counts):.2f}"
    )

    print(
        f"Maximum chunks per document: "
        f"{max(document_counts):,}"
    )

    print(f"Minimum content tokens: {min(content_counts)}")
    print(f"Maximum content tokens: {max(content_counts)}")
    print(f"Average content tokens: {mean(content_counts):.2f}")
    print(f"Maximum model input tokens: {max(model_counts)}")
    print(f"Total content tokens: {sum(content_counts):,}")
    print(f"Processing time: {duration:.2f} seconds")

    print(
        f"Throughput: "
        f"{len(chunk_ids) / duration:,.2f} chunks/second"
    )

    print(
        f"Output size: "
        f"{output.stat().st_size / 1048576:.2f} MiB"
    )

    print(f"Output file: {output.relative_to(PROJECT_DIR)}")
    print(f"SHA-256: {fingerprint}")
    print("Validation: PASSED")
    print("Recursive chunking completed successfully.")


if __name__ == "__main__":
    main()
