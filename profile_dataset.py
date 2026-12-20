from pathlib import Path
from collections import Counter
from statistics import mean, median
import re
import time

from transformers import AutoTokenizer


# 1. Define dataset location and model settings
DATA_DIR = Path(__file__).resolve().parent / "data/raw/confluence"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512


# 2. Load the existing local tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)


# 3. Locate all text documents
files = sorted(DATA_DIR.glob("*.txt"))

if not files:
    raise RuntimeError("No text documents found.")

print(f"Documents discovered: {len(files)}")
print("Starting dataset profiling...\n")

start_time = time.perf_counter()


# 4. Initialise statistics
stats = Counter()
document_ids = Counter()

character_counts = []
word_counts = []
token_counts = []


# 5. Inspect every document
for index, file in enumerate(files, start=1):

    # Extract the original dataset ID
    match = re.fullmatch(
        r"(dsid_[0-9a-f]{32})__.+\.txt",
        file.name
    )

    if match:
        document_ids[match.group(1)] += 1
    else:
        stats["invalid_filenames"] += 1

    # Read and validate UTF-8 encoding
    try:
        text = file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        stats["encoding_errors"] += 1
        continue
    except OSError:
        stats["read_errors"] += 1
        continue

    # Check for empty documents
    if not text.strip():
        stats["empty_documents"] += 1
        continue

    stats["valid_documents"] += 1

    # Measure document length
    character_counts.append(len(text))
    word_counts.append(len(text.split()))

    # Detect Markdown headings
    if re.search(r"^#{1,6}\s+\S", text, re.MULTILINE):
        stats["markdown_headings"] += 1

    # Detect literal escaped newline characters
    if "\\n" in text:
        stats["escaped_newlines"] += 1

    # Detect literal escaped quotation marks
    if '\\"' in text:
        stats["escaped_quotes"] += 1

    # Count tokens without truncating the document
    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    token_count = len(tokens)
    token_counts.append(token_count)

    if token_count > MAX_TOKENS:
        stats["exceeds_token_limit"] += 1

    # Display progress
    if index % 500 == 0:
        print(f"Scanned {index}/{len(files)} documents")


# 6. Calculate duplicate document IDs
duplicate_ids = sum(
    count - 1
    for count in document_ids.values()
    if count > 1
)


# 7. Define a reusable statistics function
def print_distribution(label, values):
    print(f"\n--- {label} ---")

    if not values:
        print("No valid measurements.")
        return

    print(f"Minimum: {min(values):,}")
    print(f"Maximum: {max(values):,}")
    print(f"Average: {mean(values):,.2f}")
    print(f"Median: {median(values):,.2f}")


# 8. Display final dataset statistics
print("\n" + "=" * 55)
print("ENTERPRISE DATASET PROFILING REPORT")
print("=" * 55)

print(f"Total documents: {len(files):,}")
print(f"Valid non-empty documents: {stats['valid_documents']:,}")
print(f"Empty documents: {stats['empty_documents']:,}")
print(f"UTF-8 encoding errors: {stats['encoding_errors']:,}")
print(f"File read errors: {stats['read_errors']:,}")
print(f"Invalid filenames: {stats['invalid_filenames']:,}")
print(f"Unique document IDs: {len(document_ids):,}")
print(f"Duplicate document ID occurrences: {duplicate_ids:,}")

print("\n--- Formatting characteristics ---")

print(f"Documents with Markdown headings: {stats['markdown_headings']:,}")
print(f"Documents with escaped newlines: {stats['escaped_newlines']:,}")
print(f"Documents with escaped quotes: {stats['escaped_quotes']:,}")

print_distribution("Character counts", character_counts)
print_distribution("Word counts", word_counts)
print_distribution("Token counts", token_counts)


# 9. Analyse embedding model token limits
print("\n--- Embedding model compatibility ---")
print(f"Maximum model sequence length: {MAX_TOKENS}")
print(f"Documents exceeding limit: {stats['exceeds_token_limit']:,}")

if token_counts:
    percentage = (
        stats["exceeds_token_limit"] / len(token_counts)
    ) * 100

    print(f"Percentage exceeding limit: {percentage:.2f}%")


# 10. Report processing time
elapsed = time.perf_counter() - start_time

print(f"\nProfiling duration: {elapsed:.2f} seconds")
print("Dataset profiling completed.")