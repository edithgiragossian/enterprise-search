
import json
import hashlib
import time
from pathlib import Path


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "normalised_documents.jsonl"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "normalised_documents_v2.jsonl"
)

EXPECTED_DOCUMENTS = 1000

MAX_ACTUAL_NEWLINES = 3
MIN_ESCAPED_NEWLINES = 20
MIN_ESCAPE_RATIO = 10


# ============================================================
# 2. Advanced normalisation function
# ============================================================

def advanced_normalise(text):

    escaped = text.count("\\n")
    actual = text.count("\n")

    ratio = escaped / max(actual, 1)

    if escaped == 0:
        return text, "no_escaped_newlines"

    if not (
        actual <= MAX_ACTUAL_NEWLINES
        and escaped >= MIN_ESCAPED_NEWLINES
        and ratio >= MIN_ESCAPE_RATIO
    ):
        return text, "ambiguous_formatting"

    has_code_fences = (
        "```" in text or "~~~" in text
    )

    has_double_backslash = "\\\\n" in text

    if has_code_fences and has_double_backslash:
        return text, "multiple_risk_indicators"

    if has_code_fences:
        return text, "code_fence_detected"

    if has_double_backslash:
        return text, "double_backslash_detected"

    # Experimental newline decoding.
    # Escaped quotation marks remain unchanged.
    decoded = text.replace("\\n", "\n")

    return decoded, "newlines_decoded"


# ============================================================
# 3. Initialise processing statistics
# ============================================================

processed_documents = []
seen_ids = set()
reason_counts = {}

modified_count = 0
preserved_count = 0

original_characters = 0
advanced_characters = 0

restored_newlines = 0
additional_paragraphs = 0

start_time = time.perf_counter()

print("=" * 60)
print("ADVANCED DOCUMENT NORMALISATION V2")
print("=" * 60)


# ============================================================
# 4. Process Version 1 documents
# ============================================================

with INPUT_FILE.open("r", encoding="utf-8") as file:

    for index, line in enumerate(file, start=1):

        record = json.loads(line)

        document_id = record["document_id"]
        original_text = record["text"]

        if document_id in seen_ids:
            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        seen_ids.add(document_id)

        # Verify Version 1 content integrity.
        input_hash = hashlib.sha256(
            original_text.encode("utf-8")
        ).hexdigest()

        if input_hash != record["normalised_sha256"]:
            raise ValueError(
                f"Version 1 hash mismatch: {document_id}"
            )

        advanced_text, reason = advanced_normalise(
            original_text
        )

        modified = advanced_text != original_text

        reason_counts[reason] = (
            reason_counts.get(reason, 0) + 1
        )

        if modified:
            modified_count += 1
        else:
            preserved_count += 1

        if not advanced_text.strip():
            raise ValueError(
                f"Empty document: {document_id}"
            )

        original_characters += len(original_text)
        advanced_characters += len(advanced_text)

        newline_difference = (
            advanced_text.count("\n")
            - original_text.count("\n")
        )

        restored_newlines += newline_difference

        before_paragraphs = sum(
            bool(part.strip())
            for part in original_text.split("\n\n")
        )

        after_paragraphs = sum(
            bool(part.strip())
            for part in advanced_text.split("\n\n")
        )

        additional_paragraphs += (
            after_paragraphs - before_paragraphs
        )

        # Preserve Version 1 lineage information.
        updated_record = record.copy()

        updated_record["v1_sha256"] = input_hash

        updated_record["v1_character_count"] = len(
            original_text
        )

        updated_record["v1_normalisation_applied"] = (
            record["normalisation_applied"]
        )

        # Update the current document content and metadata.
        updated_record["text"] = advanced_text

        updated_record["normalisation_version"] = 2

        updated_record["advanced_normalisation_applied"] = (
            modified
        )

        updated_record["advanced_normalisation_reason"] = (
            reason
        )

        updated_record["normalisation_applied"] = (
            record["normalisation_applied"] or modified
        )

        updated_record["restored_newlines"] = (
            newline_difference
        )

        updated_record["normalised_character_count"] = (
            len(advanced_text)
        )

        updated_record["normalised_sha256"] = (
            hashlib.sha256(
                advanced_text.encode("utf-8")
            ).hexdigest()
        )

        updated_record["escaped_newlines_detected"] = (
            "\\n" in advanced_text
        )

        updated_record["escaped_quotes_detected"] = (
            '\\"' in advanced_text
        )

        processed_documents.append(updated_record)

        if index % 100 == 0:
            print(
                f"Processed: {index:,}/"
                f"{EXPECTED_DOCUMENTS:,}"
            )


# ============================================================
# 5. Validate processed documents
# ============================================================

if len(processed_documents) != EXPECTED_DOCUMENTS:
    raise ValueError("Document count mismatch.")

if len(seen_ids) != EXPECTED_DOCUMENTS:
    raise ValueError("Unique document ID count mismatch.")

if modified_count + preserved_count != EXPECTED_DOCUMENTS:
    raise ValueError("Processing statistics mismatch.")

if sum(reason_counts.values()) != EXPECTED_DOCUMENTS:
    raise ValueError("Classification count mismatch.")

if modified_count != reason_counts.get(
    "newlines_decoded", 0
):
    raise ValueError("Modification count mismatch.")

if original_characters - advanced_characters != restored_newlines:
    raise ValueError("Character transformation mismatch.")


# ============================================================
# 6. Save Version 2 dataset
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_text = "".join(
    json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True
    ) + "\n"
    for record in processed_documents
)

output_bytes = output_text.encode("utf-8")

OUTPUT_FILE.write_bytes(output_bytes)

output_sha256 = hashlib.sha256(
    output_bytes
).hexdigest()

elapsed_time = time.perf_counter() - start_time


# ============================================================
# 7. Print advanced normalisation report
# ============================================================

print("\n" + "=" * 60)
print("ADVANCED NORMALISATION REPORT")
print("=" * 60)

print(f"Documents processed: {len(processed_documents):,}")
print(f"Unique document IDs: {len(seen_ids):,}")
print(f"Modified documents: {modified_count:,}")
print(f"Preserved documents: {preserved_count:,}")

print("\nCLASSIFICATION RESULTS")
print("-" * 60)

for reason, count in sorted(reason_counts.items()):
    print(f"{reason}: {count:,}")

print("\nFORMATTING RESULTS")
print("-" * 60)

print(f"Original characters: {original_characters:,}")
print(f"Advanced characters: {advanced_characters:,}")

print(
    f"Characters removed: "
    f"{original_characters - advanced_characters:,}"
)

print(f"Restored newlines: {restored_newlines:,}")

print(
    f"Additional paragraph segments: "
    f"{additional_paragraphs:,}"
)

print("\nPERFORMANCE")
print("-" * 60)

print(f"Processing time: {elapsed_time:.2f} seconds")

if elapsed_time > 0:
    print(
        f"Throughput: "
        f"{len(processed_documents) / elapsed_time:.2f} "
        f"documents/second"
    )

print("\nValidation: PASSED")

print(
    f"Output file: "
    f"{OUTPUT_FILE.relative_to(PROJECT_DIR)}"
)

print(f"Output SHA-256: {output_sha256}")

print("=" * 60)
