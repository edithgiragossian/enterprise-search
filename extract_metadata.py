import json
import re
import hashlib
import time

from pathlib import Path
from collections import Counter
from datetime import date

from transformers import AutoTokenizer


# Configuration

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_FILES = {
    "v1": PROCESSED_DIR / "normalised_documents.jsonl",
    "v2": PROCESSED_DIR / "normalised_documents_v2.jsonl"
}

OUTPUT_FILES = {
    "v1": PROCESSED_DIR / "enriched_documents_v1.jsonl",
    "v2": PROCESSED_DIR / "enriched_documents_v2.jsonl"
}

MANIFEST_FILE = PROCESSED_DIR / "development_manifest.json"

EXPECTED_DOCUMENTS = 1000
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_MODEL_TOKENS = 512
METADATA_SCHEMA_VERSION = 1


# Detection patterns

TYPE_PATTERNS = {
    "postmortem": r"\bpost[\s-]?mortem\b|\bincident[\s-]+review\b",
    "playbook": r"\bplaybook\b",
    "runbook": r"\brunbook\b",
    "prd": r"\bprd\b|\bproduct[\s-]+requirements\b",
    "adr": r"\badr\b|\barchitecture[\s-]+decision[\s-]+record\b",
    "policy": r"\bpolicy\b|\bpolicies\b",
    "status_report": r"\bstatus[\s-]+(?:report|update)\b",
    "design": r"\bdesign\b",
    "guide": r"\bguide\b|\bguidelines\b",
    "procedure": r"\bprocedures?\b",
    "checklist": r"\bchecklist\b",
    "specification": r"\bspecifications?\b|\bspec\b",
    "standard": r"\bstandards?\b",
    "report": r"\breport\b",
    "roadmap": r"\broadmap\b",
    "proposal": r"\bproposal\b",
    "plan": r"\bplan\b",
    "reference": r"\breference\b",
    "catalog": r"\bcatalog(?:ue)?\b",
    "protocol": r"\bprotocol\b"
}

TYPE_PATTERNS = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in TYPE_PATTERNS.items()
}

MARKDOWN_PATTERN = re.compile(
    r"^ {0,3}(#{1,6})[ \t]+(\S.*)$"
)

COLON_PATTERN = re.compile(
    r"^[A-Za-z][^:\n]{0,79}:[ \t]*$"
)

FENCE_PATTERN = re.compile(
    r"^ {0,3}(`{3,}|~{3,})(.*)$"
)

EXTENSION_PATTERN = re.compile(
    r"\.(json|md|txt|pdf|docx|yaml|yml|csv|xlsx|html)$",
    re.IGNORECASE
)

DATE_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
)


# Title extraction

def extract_title(text):

    title = next(
        (
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ),
        ""
    )

    if not title:
        raise ValueError("Document has no extractable title")

    return title


# Date candidate extraction

def extract_dates(title):

    valid_dates = []

    for candidate in DATE_PATTERN.findall(title):

        try:
            date.fromisoformat(candidate)

            if candidate not in valid_dates:
                valid_dates.append(candidate)

        except ValueError:
            continue

    return valid_dates


# Document type classification

def classify_document(title):

    return [
        name
        for name, pattern in TYPE_PATTERNS.items()
        if pattern.search(title)
    ]


# Section heading extraction

def extract_headings(text):

    lines = text.split("\n")

    headings = []

    fence_char = None
    fence_length = 0

    code_block_count = 0

    title_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip()
        ),
        -1
    )

    for index, line in enumerate(lines):

        fence_match = FENCE_PATTERN.match(line)

        if fence_match:

            marker = fence_match.group(1)
            remainder = fence_match.group(2)

            if fence_char is None:

                fence_char = marker[0]
                fence_length = len(marker)

                continue

            elif (
                marker[0] == fence_char
                and len(marker) >= fence_length
                and not remainder.strip()
            ):

                fence_char = None
                fence_length = 0
                code_block_count += 1

                continue

        if fence_char is not None:
            continue

        if index == title_index:
            continue

        markdown_match = MARKDOWN_PATTERN.match(line)

        if markdown_match:

            headings.append({
                "text": markdown_match.group(2).strip(),
                "line_number": index + 1,
                "heading_type": "markdown",
                "heading_level": len(
                    markdown_match.group(1)
                )
            })

            continue

        if COLON_PATTERN.match(line):

            candidate = line.strip()[:-1].strip()

            previous_blank = (
                index == 0
                or not lines[index - 1].strip()
            )

            next_content = any(
                item.strip()
                for item in lines[index + 1:index + 4]
            )

            if (
                candidate
                and candidate[0].isupper()
                and previous_blank
                and next_content
            ):

                headings.append({
                    "text": candidate,
                    "line_number": index + 1,
                    "heading_type": "colon",
                    "heading_level": None
                })

    return headings, code_block_count, fence_char is not None


# Document metadata enrichment

def enrich_document(document, tokenizer, version):

    text = document["text"]

    title = extract_title(text)

    document_types = classify_document(title)

    date_candidates = extract_dates(title)

    headings, code_blocks, unclosed_fence = (
        extract_headings(text)
    )

    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    paragraphs = [
        paragraph
        for paragraph in re.split(
            r"\n[ \t]*\n+", text
        )
        if paragraph.strip()
    ]

    enriched = document.copy()

    enriched.update({

        "title": title,

        "title_source": "first_non_empty_line",

        "title_format": (
            "filename_like"
            if EXTENSION_PATTERN.search(title)
            else "standard"
        ),

        "title_character_count": len(title),

        "file_type": Path(
            document["file_path"]
        ).suffix.lstrip(".").lower(),

        "document_type_candidates": document_types,

        "document_type_source": "title_keyword_rules",

        "document_type_match_count": len(
            document_types
        ),

        "title_date_candidates": date_candidates,

        "document_date": None,

        "author": None,

        "source_url": None,

        "word_count": len(text.split()),

        "token_count": len(tokens),

        "tokenizer_model": MODEL_NAME,

        "exceeds_model_token_limit": (
            len(tokens) > MAX_MODEL_TOKENS
        ),

        "line_count": len(text.split("\n")),

        "paragraph_count": len(paragraphs),

        "section_headings": headings,

        "section_count": len(headings),

        "code_block_count": code_blocks,

        "unclosed_code_fence_detected": unclosed_fence,

        "metadata_schema_version": METADATA_SCHEMA_VERSION,

        "metadata_input_version": version

    })

    return enriched


# Data integrity validation

def validate_document(original, enriched):

    document_id = original["document_id"]

    for key, value in original.items():

        if enriched.get(key) != value:

            raise ValueError(
                f"Original field changed: "
                f"{document_id}, {key}"
            )

    actual_hash = hashlib.sha256(
        enriched["text"].encode("utf-8")
    ).hexdigest()

    if actual_hash != original["normalised_sha256"]:

        raise ValueError(
            f"Content hash mismatch: {document_id}"
        )

    if not enriched["title"]:

        raise ValueError(
            f"Missing title: {document_id}"
        )

    if enriched["section_count"] != len(
        enriched["section_headings"]
    ):

        raise ValueError(
            f"Section count mismatch: {document_id}"
        )

    if enriched["document_type_match_count"] != len(
        enriched["document_type_candidates"]
    ):

        raise ValueError(
            f"Type count mismatch: {document_id}"
        )

    previous_line = 0

    for heading in enriched["section_headings"]:

        line_number = heading["line_number"]

        if not previous_line < line_number <= enriched["line_count"]:

            raise ValueError(
                f"Invalid heading position: {document_id}"
            )

        previous_line = line_number


# Process one normalisation version

def process_version(
    version,
    tokenizer,
    expected_paths
):

    start_time = time.perf_counter()

    input_file = INPUT_FILES[version]
    output_file = OUTPUT_FILES[version]

    records = []
    seen_ids = set()

    counts = Counter()
    type_counts = Counter()

    print("\n" + "=" * 65)
    print(f"METADATA EXTRACTION — {version.upper()}")
    print("=" * 65)

    with input_file.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:

            document = json.loads(line)

            document_id = document["document_id"]

            if document_id in seen_ids:

                raise ValueError(
                    f"Duplicate document: {document_id}"
                )

            if document_id not in expected_paths:

                raise ValueError(
                    f"Unexpected document: {document_id}"
                )

            if document["file_path"] != expected_paths[document_id]:

                raise ValueError(
                    f"File path mismatch: {document_id}"
                )

            seen_ids.add(document_id)

            enriched = enrich_document(
                document,
                tokenizer,
                version
            )

            validate_document(document, enriched)

            records.append(enriched)

            counts["documents"] += 1

            counts["words"] += enriched["word_count"]

            counts["tokens"] += enriched["token_count"]

            counts["lines"] += enriched["line_count"]

            counts["paragraphs"] += enriched["paragraph_count"]

            counts["headings"] += enriched["section_count"]

            counts["code_blocks"] += enriched["code_block_count"]

            if enriched["title_format"] == "filename_like":

                counts["filename_titles"] += 1

            if enriched["title_date_candidates"]:

                counts["dated_titles"] += 1

            match_count = enriched[
                "document_type_match_count"
            ]

            if match_count == 0:

                counts["unclassified"] += 1

            elif match_count == 1:

                counts["single_type"] += 1

            else:

                counts["multiple_types"] += 1

            if enriched["section_headings"]:

                counts["documents_with_headings"] += 1

            for heading in enriched["section_headings"]:

                counts[
                    heading["heading_type"] + "_headings"
                ] += 1

            if enriched["exceeds_model_token_limit"]:

                counts["over_token_limit"] += 1

            if enriched["unclosed_code_fence_detected"]:

                counts["unclosed_fences"] += 1

            type_counts.update(
                enriched["document_type_candidates"]
            )

            if counts["documents"] % 100 == 0:

                print(
                    f"Processed "
                    f"{counts['documents']:,} documents"
                )

    if len(records) != EXPECTED_DOCUMENTS:

        raise ValueError(
            "Unexpected document count"
        )

    if seen_ids != set(expected_paths):

        raise ValueError(
            "Document IDs do not match manifest"
        )

    records.sort(
        key=lambda record: record["document_id"]
    )

    output_text = "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True
        ) + "\n"
        for record in records
    )

    output_bytes = output_text.encode("utf-8")

    temporary_file = output_file.with_suffix(".tmp")

    temporary_file.write_bytes(output_bytes)

    temporary_file.replace(output_file)

    output_hash = hashlib.sha256(
        output_bytes
    ).hexdigest()

    elapsed = time.perf_counter() - start_time

    print("\nDOCUMENT STATISTICS")

    print(f"Documents processed: {counts['documents']:,}")

    print(f"Unique document IDs: {len(seen_ids):,}")

    print(f"Total words: {counts['words']:,}")

    print(f"Total tokens: {counts['tokens']:,}")

    print(f"Total lines: {counts['lines']:,}")

    print(f"Total paragraphs: {counts['paragraphs']:,}")

    print(f"Filename-like titles: {counts['filename_titles']:,}")

    print(f"Titles with dates: {counts['dated_titles']:,}")

    print("\nCLASSIFICATION STATISTICS")

    print(f"Single type: {counts['single_type']:,}")

    print(f"Multiple types: {counts['multiple_types']:,}")

    print(f"Unclassified: {counts['unclassified']:,}")

    print("\nDOCUMENT TYPE DISTRIBUTION")

    for name, count in type_counts.most_common():

        print(f"{name}: {count:,}")

    print("\nSTRUCTURE STATISTICS")

    print(
        f"Documents with headings: "
        f"{counts['documents_with_headings']:,}"
    )

    print(f"Total headings: {counts['headings']:,}")

    print(
        f"Markdown headings: "
        f"{counts['markdown_headings']:,}"
    )

    print(
        f"Colon headings: "
        f"{counts['colon_headings']:,}"
    )

    print(f"Complete code blocks: {counts['code_blocks']:,}")

    print(f"Unclosed fences: {counts['unclosed_fences']:,}")

    print("\nTOKEN STATISTICS")

    print(
        f"Documents exceeding 512 tokens: "
        f"{counts['over_token_limit']:,}"
    )

    print(
        f"Average tokens per document: "
        f"{counts['tokens'] / len(records):.2f}"
    )

    print("\nPERFORMANCE")

    print(f"Processing time: {elapsed:.2f} seconds")

    print(
        f"Throughput: "
        f"{len(records) / elapsed:.2f} documents/sec"
    )

    print("\nVALIDATION: PASSED")

    print(f"Output: {output_file.relative_to(PROJECT_DIR)}")

    print(f"SHA-256: {output_hash}")

    return records


# Main execution pipeline

def main():

    print("Loading development manifest...")

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8")
    )

    expected_paths = {
        document["document_id"]: document["file_path"]
        for document in manifest["documents"]
    }

    if (
        len(manifest["documents"]) != EXPECTED_DOCUMENTS
        or len(expected_paths) != EXPECTED_DOCUMENTS
    ):

        raise ValueError(
            "Invalid development manifest"
        )

    print("Loading cached BGE tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
        trust_remote_code=False
    )

    results = {}

    for version in ("v1", "v2"):

        results[version] = process_version(
            version,
            tokenizer,
            expected_paths
        )

    print("\n" + "=" * 65)
    print("CROSS-VERSION VALIDATION")
    print("=" * 65)

    for v1, v2 in zip(
        results["v1"],
        results["v2"]
    ):

        for field in (
            "document_id",
            "title",
            "file_path",
            "source",
            "original_sha256",
            "document_type_candidates",
            "title_date_candidates"
        ):

            if v1[field] != v2[field]:

                raise ValueError(
                    f"Cross-version mismatch: "
                    f"{v1['document_id']}, {field}"
                )

    print("V1 and V2 document IDs: MATCH")
    print("V1 and V2 titles: MATCH")
    print("V1 and V2 classification: MATCH")
    print("V1 and V2 source lineage: MATCH")

    print("\nMetadata extraction completed successfully.")


if __name__ == "__main__":

    main()