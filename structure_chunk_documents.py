
import argparse
import hashlib
import json
import time
from statistics import mean

from transformers import AutoTokenizer

from recursive_chunk_documents import (
    PROJECT_DIR,
    OUTPUT_DIR,
    MODEL_NAME,
    MAX_MODEL_TOKENS,
    CONFIGURATIONS,
    load_documents,
    recursive_split,
    pack_segments,
    token_count,
    sha256_text,
    validate_document_chunks,
)


def extract_sections(doc):
    text = doc["text"]
    lines = text.split("\n")

    line_offsets = []
    cursor = 0

    for line in lines:
        line_offsets.append(cursor)
        cursor += len(line) + 1

    headings = sorted(
        doc["section_headings"],
        key=lambda heading: heading["line_number"],
    )

    sections = []
    start = 0
    current_heading = None

    for heading in headings:
        line_number = heading["line_number"]

        if not 1 <= line_number <= len(lines):
            raise ValueError("Invalid heading line number")

        boundary = line_offsets[line_number - 1]

        if boundary >= len(text):
            raise ValueError("Invalid section boundary")

        if boundary > start:
            sections.append({
                "start": start,
                "end": boundary,
                "heading": current_heading,
            })

        start = boundary
        current_heading = heading

    if start < len(text):
        sections.append({
            "start": start,
            "end": len(text),
            "heading": current_heading,
        })

    if not sections:
        raise ValueError("No sections generated")

    return sections


def chunk_document(doc, tokenizer, version, config):
    budget, overlap = CONFIGURATIONS[config]
    text = doc["text"]

    sections = extract_sections(doc)
    chunks = []

    for section_index, section in enumerate(sections):
        section_start = section["start"]
        section_end = section["end"]
        heading = section["heading"]

        section_text = text[section_start:section_end]

        spans = recursive_split(
            section_text,
            0,
            len(section_text),
            tokenizer,
            budget,
        )

        packed = pack_segments(
            section_text,
            spans,
            tokenizer,
            budget,
            overlap,
        )

        for section_chunk_index, (left, right) in enumerate(packed):
            start = section_start + left
            end = section_start + right

            content = text[start:end]

            content_tokens = token_count(
                tokenizer, content
            )

            model_tokens = token_count(
                tokenizer, content, special=True
            )

            identity = (
                f"structure_v1|{doc['document_id']}|"
                f"{version}|{config}|"
                f"{doc['normalised_sha256']}|"
                f"{section_index}|{start}|{end}"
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
                "chunking_strategy": "structure",
                "chunking_schema_version": 1,
                "configuration": config,
                "chunk_index": len(chunks),
                "chunk_size": budget,
                "overlap": overlap,
                "character_start": start,
                "character_end": end,
                "content_token_count": content_tokens,
                "model_token_count": model_tokens,
                "document_sha256":
                    doc["normalised_sha256"],
                "chunk_sha256": sha256_text(content),
                "section_index": section_index,
                "section_heading":
                    heading["text"] if heading else None,
                "section_heading_type":
                    heading["heading_type"] if heading else None,
                "section_heading_level":
                    heading["heading_level"] if heading else None,
                "section_heading_line":
                    heading["line_number"] if heading else None,
                "section_character_start": section_start,
                "section_character_end": section_end,
                "section_chunk_index": section_chunk_index,
                "section_chunk_count": len(packed),
                "text": content,
            }

            if content_tokens > budget:
                raise ValueError("Content token limit exceeded")

            if model_tokens > MAX_MODEL_TOKENS:
                raise ValueError("Model token limit exceeded")

            if not section_start <= start < end <= section_end:
                raise ValueError("Chunk crosses section boundary")

            chunks.append(chunk)

    for chunk in chunks:
        chunk["document_chunk_count"] = len(chunks)

    validate_document_chunks(
        text,
        chunks,
        tokenizer,
        overlap,
    )

    return chunks, len(sections)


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
    print("ENTERPRISE STRUCTURE-AWARE CHUNKING")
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
        f"structure_{args.version}_{args.config}.jsonl"
    )

    temporary = output.with_suffix(".jsonl.tmp")

    chunk_ids = set()
    content_counts = []
    model_counts = []
    document_counts = []

    total_sections = 0
    documents_with_headings = 0
    chunks_with_headings = 0

    try:
        with temporary.open(
            "w", encoding="utf-8", newline="\n"
        ) as file:

            for index, doc in enumerate(documents, start=1):
                chunks, section_count = chunk_document(
                    doc,
                    tokenizer,
                    args.version,
                    args.config,
                )

                total_sections += section_count
                document_counts.append(len(chunks))

                if doc["section_headings"]:
                    documents_with_headings += 1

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

                    if chunk["section_heading"] is not None:
                        chunks_with_headings += 1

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
    print("STRUCTURE-AWARE CHUNKING RESULTS")
    print("=" * 60)

    print(f"Documents processed: {len(documents):,}")
    print(f"Total sections: {total_sections:,}")
    print(
        f"Documents with headings: "
        f"{documents_with_headings:,}"
    )
    print(f"Total chunks: {len(chunk_ids):,}")
    print(f"Unique chunk IDs: {len(chunk_ids):,}")
    print(f"Chunks with headings: {chunks_with_headings:,}")

    print(
        f"Heading metadata coverage: "
        f"{chunks_with_headings / len(chunk_ids):.2%}"
    )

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
    print("Structure-aware chunking completed successfully.")


if __name__ == "__main__":
    main()
