
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer


BASE = Path(__file__).resolve().parent / "data" / "processed"
CHUNK_DIR = BASE / "chunks"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_MODEL_TOKENS = 512

CONFIGURATIONS = {
    "A": (128, 32),
    "B": (256, 50),
    "C": (384, 64),
    "D": (480, 64),
}

EXPECTED_COUNTS = {
    "fixed_v1_A": 25768,
    "fixed_v1_B": 12164,
    "fixed_v1_C": 7999,
    "fixed_v1_D": 6265,
    "fixed_v2_A": 25435,
    "fixed_v2_B": 11999,
    "fixed_v2_C": 7898,
    "fixed_v2_D": 6185,
    "recursive_v1_B": 14702,
    "recursive_v2_B": 14748,
    "recursive_v1_C": 9257,
    "recursive_v2_C": 9247,
    "structure_v2_B": 19682,
    "structure_v2_C": 16164,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def count_tokens(tokenizer, text, special=False):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=special,
            truncation=False,
            verbose=False,
        )
    )


def load_sources(version):
    documents = list(
        read_jsonl(
            BASE / f"enriched_documents_{version}.jsonl"
        )
    )

    sources = {
        doc["document_id"]: doc
        for doc in documents
    }

    require(
        len(documents) == len(sources) == 1000,
        "Invalid source document count",
    )

    manifest = json.loads(
        (BASE / "development_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    manifest_ids = {
        doc["document_id"]
        for doc in manifest["documents"]
    }

    require(
        set(sources) == manifest_ids,
        "Manifest coverage mismatch",
    )

    for doc in sources.values():
        require(
            sha256_text(doc["text"])
            == doc["normalised_sha256"],
            "Invalid source document hash",
        )

    return sources


def validate_dataset(path, sources, tokenizer, global_ids):
    strategy, version, config = path.stem.split("_")
    budget, overlap = CONFIGURATIONS[config]

    grouped = defaultdict(list)
    lengths = Counter()

    total_chunks = 0
    total_tokens = 0
    maximum_model_tokens = 0

    for chunk in read_jsonl(path):
        total_chunks += 1

        chunk_id = chunk["chunk_id"]
        doc_id = chunk["document_id"]

        require(
            chunk_id not in global_ids,
            f"Duplicate chunk ID: {chunk_id}",
        )

        global_ids.add(chunk_id)

        require(
            doc_id in sources,
            f"Unknown document: {doc_id}",
        )

        source = sources[doc_id]
        text = source["text"]

        start = chunk["character_start"]
        end = chunk["character_end"]
        content = chunk["text"]

        require(
            0 <= start < end <= len(text),
            f"Invalid source boundaries: {chunk_id}",
        )

        require(
            content == text[start:end],
            f"Source text mismatch: {chunk_id}",
        )

        require(
            sha256_text(content) == chunk["chunk_sha256"],
            f"Invalid chunk hash: {chunk_id}",
        )

        require(
            chunk["document_sha256"]
            == source["normalised_sha256"],
            f"Document hash mismatch: {chunk_id}",
        )

        for field in [
            "title",
            "source",
            "file_path",
            "file_type",
            "document_type_candidates",
        ]:
            require(
                chunk[field] == source[field],
                f"Metadata mismatch: {field}",
            )

        expected_strategy = (
            "fixed_token"
            if strategy == "fixed"
            else strategy
        )

        require(
            chunk["chunking_strategy"] == expected_strategy,
            "Incorrect chunking strategy",
        )

        require(
            chunk["normalisation_version"] == version,
            "Incorrect normalisation version",
        )

        require(
            chunk["configuration"] == config,
            "Incorrect configuration",
        )

        require(
            chunk["chunk_size"] == budget
            and chunk["overlap"] == overlap,
            "Incorrect chunking parameters",
        )

        content_tokens = count_tokens(
            tokenizer, content
        )

        model_tokens = count_tokens(
            tokenizer, content, special=True
        )

        require(
            content_tokens == chunk["content_token_count"],
            "Content token count mismatch",
        )

        require(
            model_tokens == chunk["model_token_count"],
            "Model token count mismatch",
        )

        require(
            0 < content_tokens <= budget,
            "Content token budget violation",
        )

        require(
            model_tokens <= MAX_MODEL_TOKENS,
            "Model token limit violation",
        )

        document_hash = source["normalised_sha256"]

        if strategy == "fixed":
            identity = (
                f"fixed_token_v1|{doc_id}|"
                f"{version}|{config}|{document_hash}|"
                f"{chunk['token_start']}|"
                f"{chunk['token_end']}"
            )

        elif strategy == "recursive":
            identity = (
                f"recursive_v1|{doc_id}|"
                f"{version}|{config}|{document_hash}|"
                f"{start}|{end}"
            )

        else:
            identity = (
                f"structure_v1|{doc_id}|"
                f"{version}|{config}|{document_hash}|"
                f"{chunk['section_index']}|{start}|{end}"
            )

            require(
                chunk["section_character_start"]
                <= start < end
                <= chunk["section_character_end"],
                "Section boundary violation",
            )

            heading_line = chunk["section_heading_line"]

            if heading_line is not None:
                headings = [
                    heading
                    for heading in source["section_headings"]
                    if heading["line_number"] == heading_line
                ]

                require(
                    len(headings) == 1,
                    "Unknown section heading",
                )

                require(
                    chunk["section_heading"]
                    == headings[0]["text"],
                    "Section heading mismatch",
                )

        require(
            sha256_text(identity) == chunk_id,
            "Deterministic chunk ID mismatch",
        )

        lengths[content_tokens] += 1
        total_tokens += content_tokens

        maximum_model_tokens = max(
            maximum_model_tokens,
            model_tokens,
        )

        grouped[doc_id].append(chunk)

    require(
        total_chunks == EXPECTED_COUNTS[path.stem],
        "Unexpected dataset chunk count",
    )

    require(
        set(grouped) == set(sources),
        "Incomplete document coverage",
    )

    for doc_id, chunks in grouped.items():
        chunks.sort(key=lambda item: item["chunk_index"])
        text = sources[doc_id]["text"]

        require(
            chunks[0]["character_start"] == 0,
            "Missing document beginning",
        )

        require(
            chunks[-1]["character_end"] == len(text),
            "Missing document ending",
        )

        previous = None

        for index, chunk in enumerate(chunks):
            require(
                chunk["chunk_index"] == index,
                "Incorrect chunk sequence",
            )

            require(
                chunk["document_chunk_count"] == len(chunks),
                "Incorrect document chunk count",
            )

            if previous is not None:
                start = chunk["character_start"]
                previous_end = previous["character_end"]

                require(
                    start <= previous_end,
                    "Gap between chunks",
                )

                require(
                    start > previous["character_start"]
                    and chunk["character_end"] > previous_end,
                    "Invalid chunk progression",
                )

                if strategy == "fixed":
                    require(
                        previous["token_end"]
                        - chunk["token_start"] == overlap,
                        "Fixed-token overlap mismatch",
                    )

                else:
                    actual_overlap = count_tokens(
                        tokenizer,
                        text[start:previous_end],
                    )

                    require(
                        actual_overlap <= overlap,
                        "Overlap budget violation",
                    )

                if strategy == "structure":
                    if (
                        chunk["section_index"]
                        != previous["section_index"]
                    ):
                        require(
                            start == previous_end,
                            "Overlap across sections",
                        )

            previous = chunk

    print(f"\nDataset: {path.name}")
    print(f"Documents validated: {len(grouped):,}")
    print(f"Chunks validated: {total_chunks:,}")
    print(f"Total content tokens: {total_tokens:,}")
    print(f"Maximum model tokens: {maximum_model_tokens}")

    for threshold in [16, 32, 64]:
        count = sum(
            frequency
            for length, frequency in lengths.items()
            if length < threshold
        )

        print(
            f"Chunks below {threshold} tokens: "
            f"{count:,} ({count / total_chunks:.2%})"
        )

    fingerprint = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    print(f"SHA-256: {fingerprint}")
    print("Validation: PASSED")

    return total_chunks


def main():
    print("=" * 60)
    print("ENTERPRISE CHUNK VALIDATION")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )

    sources = {
        version: load_sources(version)
        for version in ["v1", "v2"]
    }

    global_ids = set()
    total_chunks = 0

    for name in sorted(EXPECTED_COUNTS):
        path = CHUNK_DIR / f"{name}.jsonl"

        require(
            path.is_file(),
            f"Missing dataset: {path.name}",
        )

        version = name.split("_")[1]

        total_chunks += validate_dataset(
            path,
            sources[version],
            tokenizer,
            global_ids,
        )

    require(
        total_chunks == len(global_ids),
        "Cross-dataset chunk ID collision",
    )

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Datasets validated: {len(EXPECTED_COUNTS)}")
    print(f"Total chunks validated: {total_chunks:,}")
    print(f"Globally unique chunk IDs: {len(global_ids):,}")
    print("Cross-dataset uniqueness: PASSED")
    print("ALL VALIDATION CHECKS: PASSED")


if __name__ == "__main__":
    main()
