
import json
import random
import hashlib
from pathlib import Path
from collections import Counter


# 1. Project configuration

PROJECT_DIR = Path(__file__).resolve().parent

EVALUATION_DIR = PROJECT_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVALUATION_DIR / "questions.jsonl"

MANIFEST_FILE = (
    PROJECT_DIR / "data" / "processed" / "development_manifest.json"
)

DEVELOPMENT_FILE = (
    EVALUATION_DIR / "development_questions.jsonl"
)

TEST_FILE = EVALUATION_DIR / "test_questions.jsonl"

RANDOM_SEED = 42
DEVELOPMENT_RATIO = 0.70


# 2. Load the development dataset manifest

with MANIFEST_FILE.open("r", encoding="utf-8") as file:
    manifest = json.load(file)

selected_ids = {
    document["document_id"]
    for document in manifest["documents"]
}

if len(selected_ids) != manifest["selected_document_count"]:
    raise ValueError("Manifest document count mismatch.")

print(f"Selected documents: {len(selected_ids):,}")


# 3. Load original evaluation questions

with QUESTIONS_FILE.open("r", encoding="utf-8") as file:

    questions = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

question_ids = [
    question["question_id"]
    for question in questions
]

if len(question_ids) != len(set(question_ids)):
    raise ValueError("Duplicate question IDs found.")

print(f"Original evaluation questions: {len(questions):,}")


# 4. Filter fully covered questions

eligible_questions = []

for question in questions:

    expected_ids = set(question["expected_doc_ids"])

    if expected_ids and expected_ids.issubset(selected_ids):

        eligible_questions.append(question)

eligible_questions.sort(
    key=lambda question: question["question_id"]
)

if len(eligible_questions) < 2:
    raise RuntimeError("Insufficient eligible questions.")

print(f"Eligible questions: {len(eligible_questions):,}")


# 5. Group questions sharing ground-truth documents

groups = []

for question in eligible_questions:

    expected_ids = set(question["expected_doc_ids"])

    matching_groups = []

    for index, group in enumerate(groups):

        if expected_ids & group["document_ids"]:
            matching_groups.append(index)

    new_group = {
        "questions": [question],
        "document_ids": expected_ids.copy()
    }

    for index in reversed(matching_groups):

        existing_group = groups.pop(index)

        new_group["questions"].extend(
            existing_group["questions"]
        )

        new_group["document_ids"].update(
            existing_group["document_ids"]
        )

    groups.append(new_group)

shared_groups = sum(
    len(group["questions"]) > 1
    for group in groups
)

print(f"Independent question groups: {len(groups):,}")

print(f"Groups sharing evidence: {shared_groups:,}")


# 6. Calculate target split sizes

target_development = round(
    len(eligible_questions) * DEVELOPMENT_RATIO
)

target_test = (
    len(eligible_questions) - target_development
)

print(f"Target development questions: {target_development}")

print(f"Target test questions: {target_test}")


# 7. Generate reproducible candidate splits

rng = random.Random(RANDOM_SEED)

overall_types = Counter(
    question["question_type"]
    for question in eligible_questions
)

best_score = None
best_development = None
best_test = None

for attempt in range(2000):

    shuffled_groups = groups.copy()

    rng.shuffle(shuffled_groups)

    development_questions = []
    test_questions = []

    for group in shuffled_groups:

        group_questions = group["questions"]

        if (
            len(development_questions)
            + len(group_questions)
            <= target_development
        ):

            development_questions.extend(group_questions)

        else:

            test_questions.extend(group_questions)

    if not development_questions or not test_questions:
        continue

    development_types = Counter(
        question["question_type"]
        for question in development_questions
    )

    size_error = abs(
        len(development_questions) - target_development
    )

    category_error = sum(
        abs(
            development_types[question_type]
            - count * DEVELOPMENT_RATIO
        )
        for question_type, count in overall_types.items()
    )

    score = (size_error, category_error)

    if best_score is None or score < best_score:

        best_score = score

        best_development = development_questions.copy()

        best_test = test_questions.copy()

if best_development is None or best_test is None:
    raise RuntimeError("Unable to create valid splits.")

development_questions = sorted(
    best_development,
    key=lambda question: question["question_id"]
)

test_questions = sorted(
    best_test,
    key=lambda question: question["question_id"]
)


# 8. Validate question separation

development_ids = {
    question["question_id"]
    for question in development_questions
}

test_ids = {
    question["question_id"]
    for question in test_questions
}

eligible_ids = {
    question["question_id"]
    for question in eligible_questions
}

if development_ids & test_ids:
    raise RuntimeError("Question overlap detected.")

if development_ids | test_ids != eligible_ids:
    raise RuntimeError("Eligible questions are missing.")


# 9. Validate ground-truth evidence separation

development_evidence = {
    document_id
    for question in development_questions
    for document_id in question["expected_doc_ids"]
}

test_evidence = {
    document_id
    for question in test_questions
    for document_id in question["expected_doc_ids"]
}

shared_evidence = development_evidence & test_evidence

if shared_evidence:
    raise RuntimeError("Shared ground-truth evidence detected.")

if not (
    development_evidence | test_evidence
).issubset(selected_ids):

    raise RuntimeError("Required evidence is unavailable.")


# 10. Save JSONL files and calculate checksums

def save_jsonl(output_file, records):

    content = "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True
        ) + "\n"
        for record in records
    )

    content_bytes = content.encode("utf-8")

    output_file.write_bytes(content_bytes)

    return hashlib.sha256(content_bytes).hexdigest()


development_checksum = save_jsonl(
    DEVELOPMENT_FILE,
    development_questions
)

test_checksum = save_jsonl(
    TEST_FILE,
    test_questions
)


# 11. Display question category distribution

development_types = Counter(
    question["question_type"]
    for question in development_questions
)

test_types = Counter(
    question["question_type"]
    for question in test_questions
)

print("\n--- Question category distribution ---")

for question_type in sorted(overall_types):

    print(
        f"{question_type}: "
        f"development={development_types[question_type]}, "
        f"test={test_types[question_type]}"
    )


# 12. Display final evaluation report

print("\n" + "=" * 55)

print("EVALUATION SPLIT REPORT")

print("=" * 55)

print(f"Random seed: {RANDOM_SEED}")

print(f"Total eligible questions: {len(eligible_questions)}")

print(f"Development questions: {len(development_questions)}")

print(f"Held-out test questions: {len(test_questions)}")

print(f"Development evidence documents: {len(development_evidence)}")

print(f"Test evidence documents: {len(test_evidence)}")

print(f"Overlapping questions: {len(development_ids & test_ids)}")

print(f"Overlapping evidence documents: {len(shared_evidence)}")

print("Evaluation validation: PASSED")

print("\nDevelopment file:")

print(DEVELOPMENT_FILE.relative_to(PROJECT_DIR))

print(f"SHA-256: {development_checksum}")

print("\nTest file:")

print(TEST_FILE.relative_to(PROJECT_DIR))

print(f"SHA-256: {test_checksum}")

print("\nEvaluation splits successfully created.")
