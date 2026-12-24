
import json
import hashlib
import time
from pathlib import Path


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = (
    PROJECT_DIR / "data" / "processed" / "development_manifest.json"
)

OUTPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "normalised_documents.jsonl"
)


# ============================================================
# 2. Document normalisation function
# ============================================================

def normalise_text(text):
    original_text = text

    # Remove a UTF-8 byte order mark if present.
    text = text.removeprefix("\ufeff")

    # Standardise line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Detect potentially escaped document content.
    escaped_newlines = "\\n" in text
    escaped_quotes = '\\"' in text

    # Remove empty lines at the document boundaries.
    # Preserve indentation and internal formatting.
    text = text.strip("\n")

    return {
        "text": text,
        "modified": text != original_text,
        "escaped_newlines_detected": escaped_newlines,
        "escaped_quotes_detected": escaped_quotes,
    }


# ============================================================
# 3. Load development manifest
# ============================================================

with MANIFEST_FILE.open("r", encoding="utf-8") as file:
    manifest = json.load(file)

documents = manifest["documents"]
expected_count = manifest["selected_document_count"]

if len(documents) != expected_count:
    raise ValueError("Manifest document count mismatch.")

print("=" * 60)
print("ENTERPRISE DOCUMENT NORMALISATION")
print("=" * 60)
print(f"Documents selected: {len(documents):,}")


# ============================================================
# 4. Initialise processing statistics
# ============================================================

processed_documents = []
seen_ids = set()

modified_count = 0
unchanged_count = 0
escaped_newline_count = 0
escaped_quote_count = 0

original_characters = 0
normalised_characters = 0

start_time = time.perf_counter()


# ============================================================
# 5. Process selected documents
# ============================================================

for index, document in enumerate(documents, start=1):

    document_id = document["document_id"]
    relative_path = document["file_path"]

    if document_id in seen_ids:
        raise ValueError(f"Duplicate document ID: {document_id}")

    seen_ids.add(document_id)

    file_path = PROJECT_DIR / relative_path

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    # Read original bytes without automatic newline conversion.
    raw_bytes = file_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8")

    if not raw_text.strip():
        raise ValueError(f"Empty document: {document_id}")

    result = normalise_text(raw_text)
    normalised_text = result["text"]

    if not normalised_text.strip():
        raise ValueError(
            f"Empty normalised document: {document_id}"
        )

    original_characters += len(raw_text)
    normalised_characters += len(normalised_text)

    if result["modified"]:
        modified_count += 1
    else:
        unchanged_count += 1

    if result["escaped_newlines_detected"]:
        escaped_newline_count += 1

    if result["escaped_quotes_detected"]:
        escaped_quote_count += 1

    processed_documents.append({
        "document_id": document_id,
        "source": manifest["source"],
        "file_path": relative_path,
        "text": normalised_text,
        "original_character_count": len(raw_text),
        "normalised_character_count": len(normalised_text),
        "normalisation_applied": result["modified"],
        "escaped_newlines_detected": (
            result["escaped_newlines_detected"]
        ),
        "escaped_quotes_detected": (
            result["escaped_quotes_detected"]
        ),
        "original_sha256": hashlib.sha256(
            raw_bytes
        ).hexdigest(),
        "normalised_sha256": hashlib.sha256(
            normalised_text.encode("utf-8")
        ).hexdigest(),
    })

    if index % 100 == 0:
        print(f"Processed: {index:,}/{expected_count:,}")


# ============================================================
# 6. Validate processed documents
# ============================================================

if len(processed_documents) != expected_count:
    raise ValueError("Processed document count mismatch.")

if len(seen_ids) != expected_count:
    raise ValueError("Unique document ID count mismatch.")

if modified_count + unchanged_count != expected_count:
    raise ValueError("Normalisation statistics mismatch.")


# ============================================================
# 7. Save normalised documents
# ============================================================

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

output_text = "".join(
    json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n"
    for document in processed_documents
)

output_bytes = output_text.encode("utf-8")

OUTPUT_FILE.write_bytes(output_bytes)

output_sha256 = hashlib.sha256(output_bytes).hexdigest()

elapsed_time = time.perf_counter() - start_time


# ============================================================
# 8. Print processing report
# ============================================================

print("\n" + "=" * 60)
print("NORMALISATION REPORT")
print("=" * 60)

print(f"Documents processed: {len(processed_documents):,}")
print(f"Unique document IDs: {len(seen_ids):,}")
print(f"Modified documents: {modified_count:,}")
print(f"Unchanged documents: {unchanged_count:,}")

print(
    f"Documents with escaped newlines: "
    f"{escaped_newline_count:,}"
)

print(
    f"Documents with escaped quotes: "
    f"{escaped_quote_count:,}"
)

print(f"Original characters: {original_characters:,}")
print(f"Normalised characters: {normalised_characters:,}")

print(
    f"Characters removed: "
    f"{original_characters - normalised_characters:,}"
)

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
