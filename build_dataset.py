
import json
import random
import re
import hashlib
from pathlib import Path


# 1. Project configuration

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "raw" / "confluence"

QUESTIONS_FILE = (
    PROJECT_DIR / "data" / "evaluation" / "questions.jsonl"
)

OUTPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "development_manifest.json"
)

TARGET_SIZE = 1000
RANDOM_SEED = 42


# 2. Discover and validate available documents

documents = {}

for file in sorted(DATA_DIR.glob("*.txt")):

    match = re.fullmatch(
        r"(dsid_[0-9a-f]{32})__.+\.txt",
        file.name
    )

    if not match:
        raise ValueError(f"Invalid filename: {file.name}")

    document_id = match.group(1)

    if document_id in documents:
        raise ValueError(f"Duplicate document ID: {document_id}")

    documents[document_id] = file

if not documents:
    raise RuntimeError("No documents found.")

available_ids = set(documents)

print(f"Available documents: {len(documents):,}")


# 3. Load evaluation questions

with QUESTIONS_FILE.open("r", encoding="utf-8") as file:

    questions = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

question_ids = [question["question_id"] for question in questions]

if len(question_ids) != len(set(question_ids)):
    raise ValueError("Duplicate evaluation question IDs found.")

print(f"Total evaluation questions: {len(questions):,}")


# 4. Identify fully covered evaluation questions

eligible_questions = []
required_ids = set()

for question in questions:

    expected_ids = set(question["expected_doc_ids"])

    if expected_ids and expected_ids.issubset(available_ids):

        eligible_questions.append(question)

        required_ids.update(expected_ids)

print(f"Eligible questions: {len(eligible_questions):,}")

print(f"Required documents: {len(required_ids):,}")


# 5. Validate target dataset size

if TARGET_SIZE < len(required_ids):
    raise ValueError(
        "Target size is smaller than the required document count."
    )

if TARGET_SIZE > len(available_ids):
    raise ValueError(
        "Target size exceeds the available document count."
    )


# 6. Select additional documents

remaining_ids = sorted(available_ids - required_ids)

additional_needed = TARGET_SIZE - len(required_ids)

rng = random.Random(RANDOM_SEED)

sampled_ids = set(
    rng.sample(remaining_ids, additional_needed)
)

selected_ids = sorted(required_ids | sampled_ids)

print(f"Additional sampled documents: {len(sampled_ids):,}")


# 7. Validate the final selection

if len(selected_ids) != TARGET_SIZE:
    raise RuntimeError("Incorrect final dataset size.")

if not required_ids.issubset(selected_ids):
    raise RuntimeError("Required documents are missing.")

if len(selected_ids) != len(set(selected_ids)):
    raise RuntimeError("Duplicate selected documents found.")

for question in eligible_questions:

    expected_ids = set(question["expected_doc_ids"])

    if not expected_ids.issubset(selected_ids):
        raise RuntimeError(
            f"Missing evidence for {question['question_id']}"
        )


# 8. Build the dataset manifest

manifest = {
    "dataset": "EnterpriseRAG-Bench",
    "dataset_version": "v1.0.0",
    "source": "confluence",
    "random_seed": RANDOM_SEED,
    "total_available_documents": len(available_ids),
    "selected_document_count": len(selected_ids),
    "documents": [
        {
            "document_id": document_id,
            "file_path": documents[document_id]
            .relative_to(PROJECT_DIR)
            .as_posix()
        }
        for document_id in selected_ids
    ]
}


# 9. Save the manifest

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

manifest_bytes = (
    json.dumps(manifest, indent=4, ensure_ascii=False) + "\n"
).encode("utf-8")

OUTPUT_FILE.write_bytes(manifest_bytes)


# 10. Calculate reproducibility checksum

checksum = hashlib.sha256(manifest_bytes).hexdigest()


# 11. Display final results

print("\n" + "=" * 55)

print("DEVELOPMENT DATASET REPORT")

print("=" * 55)

print(f"Random seed: {RANDOM_SEED}")

print(f"Required documents: {len(required_ids):,}")

print(f"Additional documents: {len(sampled_ids):,}")

print(f"Total selected documents: {len(selected_ids):,}")

print(f"Eligible evaluation questions: {len(eligible_questions):,}")

print("Dataset validation: PASSED")

print(f"Manifest: {OUTPUT_FILE.relative_to(PROJECT_DIR)}")

print(f"SHA-256: {checksum}")

print("\nDevelopment dataset successfully created.")
