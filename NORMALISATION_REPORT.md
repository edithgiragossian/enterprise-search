
# Enterprise Search & RAG System
# Document Normalisation Report

## 1. Executive Summary

This report documents the design, implementation,
experimentation and validation of the document
normalisation pipeline for the Enterprise Search
and Retrieval-Augmented Generation (RAG) System.

The pipeline prepares enterprise documents for
metadata extraction, structure-aware chunking,
embedding generation and retrieval.

Two normalisation versions were implemented:

- Version 1: Conservative basic text normalisation.
- Version 2: Experimental heuristic-based newline decoding.

Both versions preserve the original document identities
and maintain traceable content fingerprints.

### Key Results

| Metric | Result |
|---|---:|
| Development documents | 1,000 |
| Version 1 modified documents | 468 |
| Version 2 additionally modified documents | 108 |
| Restored newlines | 15,077 |
| Additional paragraph segments | 2,979 |
| Missing documents | 0 |
| Unexpected documents | 0 |
| Independent validation errors | 0 |
| Reproducible V2 executions | 3/3 |
| Additional financial cost | $0.00 AUD |

Version 2 remains experimental pending retrieval
evaluation and further semantic validation.

---

## 2. Dataset Information

| Property | Value |
|---|---|
| Dataset | EnterpriseRAG-Bench |
| Dataset version | v1.0.0 |
| Source | Confluence |
| Available source documents | 5,000 |
| Selected development documents | 1,000 |
| Development evaluation questions | 43 |
| Held-out evaluation questions | 18 |
| Random seed | 42 |
| Processing environment | Local Intel iMac |

Dataset repository:

https://github.com/onyx-dot-app/EnterpriseRAG-Bench

The development corpus was constructed using a
reproducible manifest containing 1,000 documents.

The corpus is evidence-enriched to support controlled
retrieval evaluation.

It is not an unbiased random sample of the complete
EnterpriseRAG-Bench dataset.

---

## 3. Processing Environment

| Component | Configuration |
|---|---|
| Computer | iMac 27-inch, 2020 |
| Processor | Intel Core i7, 3.8 GHz, 8 cores |
| Memory | 32 GB |
| Operating system | macOS Sonoma 14.6.1 |
| Architecture | x86_64 |
| Python | 3.12.10 |
| Environment | Python virtual environment |
| Development editor | Visual Studio Code |
| Version control | Git and GitHub |

The normalisation pipeline uses Python standard
library modules:

- json
- hashlib
- pathlib
- time
- collections

No external APIs, cloud infrastructure or additional
Python packages were required for normalisation.

---

## 4. Normalisation Objectives

The objectives of the normalisation pipeline are:

1. Standardise basic document formatting.
2. Preserve original source documents.
3. Maintain stable document identities.
4. Identify inconsistent export formatting.
5. Restore potential document structure.
6. Avoid unnecessary modification of technical content.
7. Maintain reproducible processing outputs.
8. Preserve data lineage and auditability.
9. Prepare documents for downstream chunking.
10. Enable controlled retrieval experiments.

Normalisation is treated as a measurable engineering
decision rather than an unrestricted text-cleaning process.

---

## 5. Version 1: Basic Normalisation

### 5.1 Implementation

Script:

    normalise_documents.py

Input:

    data/processed/development_manifest.json

Output:

    data/processed/normalised_documents.jsonl

### 5.2 Processing Rules

Version 1 applies the following transformations:

- Remove a leading Unicode byte order mark.
- Convert CRLF line endings to LF.
- Convert standalone CR line endings to LF.
- Remove leading and trailing newline characters.
- Detect escaped newline sequences.
- Detect escaped quotation marks.
- Preserve internal whitespace and document formatting.

Escaped newline sequences and escaped quotation marks
are detected but not decoded in Version 1.

The original source files are not overwritten.

### 5.3 Version 1 Results

| Metric | Result |
|---|---:|
| Documents processed | 1,000 |
| Unique document IDs | 1,000 |
| Modified documents | 468 |
| Unchanged documents | 532 |
| Original characters | 9,440,920 |
| Normalised characters | 9,440,390 |
| Characters removed | 530 |
| Documents containing escaped newlines | 191 |
| Documents containing escaped quotes | 194 |

Approximately 46.8% of documents required basic
normalisation.

The character count reduction was approximately 0.0056%.

Character count retention does not establish semantic
information retention.

### 5.4 Version 1 Performance

| Execution | Processing Time | Throughput |
|---|---:|---:|
| Run 1 | 0.55 seconds | 1,802.93 docs/s |
| Run 2 | 0.23 seconds | 4,426.64 docs/s |

Both executions generated identical output fingerprints.

Performance differences may be influenced by operating
system caching and other runtime conditions.

The cause of the performance difference was not measured.

### 5.5 Version 1 Independent Validation

| Validation Metric | Result |
|---|---:|
| Expected documents | 1,000 |
| Records validated | 1,000 |
| Unique document IDs | 1,000 |
| Missing documents | 0 |
| Validation errors | 0 |

Validation status: PASSED.

---

## 6. Escaped Character Investigation

The Version 1 dataset contained documents with literal
escaped newline sequences and escaped quotation marks.

These patterns may represent inconsistent export
serialisation or legitimate technical syntax.

### 6.1 Escaped Character Distribution

| Category | Documents | Percentage |
|---|---:|---:|
| Escaped newlines only | 59 | 5.9% |
| Escaped quotes only | 62 | 6.2% |
| Both patterns | 132 | 13.2% |
| Neither pattern | 747 | 74.7% |
| Total affected documents | 253 | 25.3% |

The presence of escaped characters alone does not
establish that a document is incorrectly formatted.

### 6.2 Highest Escaped Newline Counts

| Document | Escaped Newlines | Actual Newlines |
|---|---:|---:|
| Client Bridge Resilience Playbook | 230 | 2 |
| Oncall contingency catalog | 217 | 2 |
| Embedded Feature Deprecation Playbook | 210 | 2 |
| Oncall decision lattice | 198 | 2 |
| Operational signal workflow | 195 | 2 |

The concentration of escaped newlines alongside very
few actual newlines suggested a potential systematic
export formatting issue.

### 6.3 Document Inspection Example

Document:

Client Bridge Resilience Playbook:
Local Circuit Breakers, Caches, and Fallbacks

Document ID:

    dsid_fdc67eaa3ad24f9ab164e5b4f8f75578

| Metric | Before | Temporary Decoding |
|---|---:|---:|
| Lines | 3 | 232 |
| Characters | 12,122 | 11,892 |
| Character reduction | 0 | 230 |

Temporary decoding restored visible headings,
paragraphs, bullet points and numbered instructions.

However, the document also contained Markdown code
fence markers and was subsequently excluded from
Version 2 decoding.

---

## 7. Heuristic-Based Detection

A rule-based heuristic was developed to identify
documents likely to contain escaped document bodies.

### 7.1 Initial Detection Rules

| Rule | Threshold |
|---|---:|
| Maximum actual newlines | 3 |
| Minimum escaped newlines | 20 |
| Minimum escape ratio | 10 |

The escape ratio is calculated as:

    escaped_newlines / max(actual_newlines, 1)

These thresholds were selected experimentally.

They are not established industry standards and have
not been validated against manually labelled ground truth.

### 7.2 Detection Results

| Category | Documents |
|---|---:|
| Total documents | 1,000 |
| Documents containing escaped newlines | 191 |
| Initial decoding candidates | 152 |
| Ambiguous documents | 39 |
| Documents without escaped newlines | 809 |

The heuristic identified 15.2% of the development corpus
as potential decoding candidates.

Approximately 79.58% of documents containing escaped
newlines satisfied the initial detection rules.

This is a candidate detection rate, not classification
accuracy.

---

## 8. Aggressive Normalisation Simulation

A temporary in-memory simulation was performed on
all 152 initial candidates.

No dataset files were modified during this experiment.

### 8.1 Simulation Results

| Metric | Before | After |
|---|---:|---:|
| Characters | 1,452,529 | 1,430,443 |
| Newline characters | 309 | 22,395 |
| Paragraph segments | 304 | 4,739 |

Additional results:

| Metric | Result |
|---|---:|
| Potential restored newlines | 22,086 |
| Additional paragraph segments | 4,435 |
| Candidates containing escaped quotes | 125 |

Paragraph segments were estimated using double-newline
separators.

These segments are potential structural boundaries,
not verified semantic paragraphs.

The simulation demonstrated substantial potential
formatting restoration but introduced concerns about
legitimate technical escape sequences.

---

## 9. Candidate Sample Inspection

Three candidates were inspected across the observed
escaped newline count distribution.

| Document | Escaped Newlines | Actual Newlines | Code Fence Markers |
|---|---:|---:|---:|
| Misc Office Ops and Runtime Quirks | 62 | 2 | 0 |
| Assurance Bridge Security Playbook | 144 | 2 | 0 |
| Client Bridge Resilience Playbook | 230 | 2 | 8 |

All three displayed improved visible document structure
after temporary newline decoding.

The third document contained eight Markdown code fence
markers, indicating the presence of technical examples.

This motivated additional conservative exclusion rules.

The inspection was a small deterministic sample and
does not establish semantic correctness across all
candidate documents.

---

## 10. Conservative Safety Filters

Additional safeguards were introduced before applying
experimental newline decoding.

### 10.1 Exclusion Rules

A candidate is preserved without advanced decoding if:

- It contains Markdown code fence markers.
- It contains double-backslash newline sequences.
- It contains both risk indicators.
- It does not satisfy the initial detection heuristic.

Escaped quotation marks are preserved.

### 10.2 Safety Filter Results

| Risk Indicator | Documents |
|---|---:|
| Code fence markers | 33 |
| Double-backslash newline sequences | 14 |
| Both indicators | 3 |
| Unique excluded candidates | 44 |
| Remaining eligible candidates | 108 |

Approximately 28.95% of the original 152 candidates
were excluded by the additional safeguards.

### 10.3 Engineering Trade-Off

| Metric | Aggressive | Conservative |
|---|---:|---:|
| Documents decoded | 152 | 108 |
| Documents preserved | 848 | 892 |
| Restored newlines | 22,086 | 15,077 |
| Additional paragraph segments | 4,435 | 2,979 |

The conservative approach retains approximately
68.26% of the potential newline restoration.

It excludes 44 documents containing identified
technical risk indicators.

The conservative approach was selected for the
experimental Version 2 dataset.

---

## 11. Version 2: Advanced Normalisation

### 11.1 Implementation

Script:

    normalise_documents_v2.py

Input:

    data/processed/normalised_documents.jsonl

Output:

    data/processed/normalised_documents_v2.jsonl

### 11.2 Processing Workflow

1. Load Version 1 document records.
2. Verify each input content fingerprint.
3. Detect duplicate document IDs.
4. Count escaped and actual newline characters.
5. Apply the initial detection heuristic.
6. Evaluate technical risk indicators.
7. Decode eligible newline sequences.
8. Preserve excluded and ambiguous documents.
9. Record processing decisions.
10. Calculate updated content fingerprints.
11. Validate aggregate processing statistics.
12. Write the separate Version 2 dataset.

Version 1 remains unchanged.

### 11.3 Classification Results

| Classification | Documents |
|---|---:|
| no_escaped_newlines | 809 |
| ambiguous_formatting | 39 |
| code_fence_detected | 30 |
| double_backslash_detected | 11 |
| multiple_risk_indicators | 3 |
| newlines_decoded | 108 |
| Total | 1,000 |

### 11.4 Version 2 Execution Results

| Metric | Result |
|---|---:|
| Documents processed | 1,000 |
| Unique document IDs | 1,000 |
| Modified documents | 108 |
| Preserved documents | 892 |
| Input characters | 9,440,390 |
| Output characters | 9,425,313 |
| Characters removed | 15,077 |
| Restored newlines | 15,077 |
| Additional paragraph segments | 2,979 |

All predicted processing counts matched the
actual execution results.

---

## 12. Data Lineage and Auditability

Version 2 records maintain metadata connecting the
processed document to its previous version and
original source.

### 12.1 Metadata Fields

| Field | Purpose |
|---|---|
| document_id | Stable source document identity |
| source | Source system |
| file_path | Relative source file location |
| text | Current document content |
| original_sha256 | Original source fingerprint |
| original_character_count | Original text length |
| v1_sha256 | Version 1 content fingerprint |
| v1_character_count | Version 1 text length |
| v1_normalisation_applied | Version 1 processing status |
| normalisation_version | Current processing version |
| advanced_normalisation_applied | Advanced modification status |
| advanced_normalisation_reason | Processing decision |
| normalisation_applied | Combined processing status |
| restored_newlines | Number of restored newlines |
| normalised_character_count | Current text length |
| normalised_sha256 | Current content fingerprint |
| escaped_newlines_detected | Remaining escaped newline flag |
| escaped_quotes_detected | Escaped quotation flag |

### 12.2 Dataset Architecture

    Raw Confluence documents
              |
              v
    Development dataset manifest
              |
              v
    Basic normalisation pipeline
              |
              v
    Version 1 dataset
              |
              v
    Heuristic detection and safety filters
              |
              v
    Version 2 experimental dataset
              |
              v
    Metadata extraction (implemented for V1 and V2)
              |
              v
    Document chunking (implemented)
              |
              v
    Embedding generation (planned)
              |
              v
    Enterprise vector indexing (planned)

The original raw documents and Version 1 dataset
remain available for traceability and comparison.

---

## 13. Version 2 Performance Measurements

Three local executions were completed on the Intel iMac.

| Execution | Processing Time | Throughput |
|---|---:|---:|
| Run 1 | 0.29 seconds | 3,507.92 docs/s |
| Run 2 | 0.25 seconds | 3,990.07 docs/s |
| Run 3 | 0.25 seconds | 3,986.87 docs/s |

### 13.1 Summary Statistics

| Metric | Result |
|---|---:|
| Mean displayed processing time | 0.263 seconds |
| Mean reported throughput | 3,828.29 docs/s |
| Minimum reported throughput | 3,507.92 docs/s |
| Maximum reported throughput | 3,990.07 docs/s |
| Identical output fingerprints | 3/3 |

The timing measurements include document processing,
validation, serialisation and output file writing.

The processing times displayed by the script are rounded.

These measurements represent preliminary local
normalisation performance.

They do not measure embedding generation, retrieval
latency or production-scale ingestion performance.

---

## 14. Dataset Evolution

| Dataset Stage | Documents | Characters |
|---|---:|---:|
| Raw development corpus | 1,000 | 9,440,920 |
| Version 1 | 1,000 | 9,440,390 |
| Version 2 | 1,000 | 9,425,313 |

### 14.1 Cumulative Results

| Metric | Result |
|---|---:|
| Characters removed by Version 1 | 530 |
| Characters removed by Version 2 | 15,077 |
| Total character reduction | 15,607 |
| Character count retained | 99.8347% |
| Character count reduction | 0.1653% |

All 1,000 document identities were preserved.

Character count retention is not equivalent to
semantic information retention.

---

## 15. File Integrity and Reproducibility

### 15.1 Generated Files

| File | Reported Size | Records |
|---|---:|---:|
| normalised_documents.jsonl | 9.7M | 1,000 |
| normalised_documents_v2.jsonl | 10M | 1,000 |

Version 2 contains additional lineage and audit
metadata, explaining its larger reported file size
despite having fewer text characters.

File sizes are rounded values reported by the
operating system.

### 15.2 Version 1 SHA-256

    c76c3de538c0098e02d3633b24946ca3a56df13d7063ae7b594c13d358ebdaac

### 15.3 Version 2 SHA-256

    d23925ee69a883a308356665b1daf9c551341af505f7108f103b7470d21e62ee

Both file fingerprints were independently verified.

Version 1 remained unchanged after Version 2 processing.

All three recorded Version 2 executions produced
identical output fingerprints.

---

## 16. Independent Record-Level Validation

A separate read-only validation procedure was executed
to compare every Version 2 record with its
corresponding Version 1 record.

### 16.1 Validation Coverage

The validation procedure checked:

- Complete file fingerprints.
- Document counts.
- Duplicate document identities.
- Missing and unexpected documents.
- Expected text transformations.
- Version 1 content fingerprints.
- Version 1 lineage fingerprints.
- Version 2 content fingerprints.
- Character counts.
- Modification flags.
- Classification reasons.
- Restored newline counts.
- Source preservation.
- Relative file path preservation.
- Original source fingerprint preservation.
- Original character count preservation.
- Version 1 normalisation flags.
- Combined normalisation flags.
- Escaped newline detection flags.
- Escaped quotation detection flags.
- Escaped quotation count preservation.
- Normalisation version.
- Non-empty document content.

Twenty record-level checks were performed for each
document, in addition to file-level and aggregate checks.

### 16.2 Independent Validation Results

| Metric | Result |
|---|---:|
| Version 1 documents | 1,000 |
| Version 2 documents | 1,000 |
| Missing documents | 0 |
| Unexpected documents | 0 |
| Modified documents | 108 |
| Preserved documents | 892 |
| Restored newlines | 15,077 |
| Validation errors | 0 |

Validation status: PASSED.

No files were modified during independent validation.

The validation procedure establishes compliance with
the intended transformation rules and metadata
integrity.

It does not establish semantic correctness.

The independent validation was executed as a temporary
Terminal script and is not yet maintained as a
standalone automated test file.

---

## 17. Future Retrieval Ablation Study

Both normalisation versions will remain available
for controlled retrieval experiments.

The objective is to measure whether advanced
normalisation improves downstream retrieval quality.

### 17.1 Controlled Variables

Where practical, the following variables will remain
constant between experiments:

- Document corpus.
- Development evaluation questions.
- Embedding model.
- Chunking configuration.
- Vector database configuration.
- Retrieval algorithm.
- Retrieval result limit.
- Hardware environment.

The normalisation version will be the experimental
variable.

### 17.2 Planned Evaluation Metrics

| Metric | Version 1 | Version 2 |
|---|---|---|
| Total generated chunks (fixed B) | 12,164 | 11,999 |
| Average chunk token count (fixed B) | 248.00 | 248.05 |
| Recall@5 | Pending | Pending |
| Precision@5 | Pending | Pending |
| MRR | Pending | Pending |
| Retrieval latency | Pending | Pending |
| Indexing time | Pending | Pending |
| Index storage size | Pending | Pending |

Document-level retrieval metrics will require
mapping retrieved chunks back to their source
document identities.

The development evaluation split will be used for
configuration selection and experimental comparison.

The held-out evaluation split will be reserved for
final evaluation rather than repeated tuning.

No retrieval improvement is claimed at this stage.

---

## 18. Reproduction Instructions

From the project root directory, activate the
Python virtual environment:

    source .venv/bin/activate

Ensure that the original source documents and
evaluation questions have been downloaded and
extracted according to DATASET_PROFILE.md.

Generate the development dataset manifest:

    python build_dataset.py

Generate the evaluation splits:

    python split_evaluation.py

Execute basic normalisation:

    python normalise_documents.py

Execute advanced normalisation:

    python normalise_documents_v2.py

Inspect generated files:

    ls -lh data/processed/normalised_documents*.jsonl

Verify document record counts:

    wc -l data/processed/normalised_documents*.jsonl

Verify output fingerprints:

    shasum -a 256 data/processed/normalised_documents*.jsonl

Expected results:

- Version 1 contains 1,000 records.
- Version 2 contains 1,000 records.
- Version 2 modifies 108 documents.
- Version 2 preserves 892 documents.
- Version 2 restores 15,077 newlines.
- Both output fingerprints match the recorded values.

Reproduction assumes identical source data, manifest,
processing rules and compatible runtime behaviour.

---

## 19. Limitations

The following limitations remain:

1. Detection thresholds were selected heuristically
   and have not been calibrated against labelled data.

2. Escaped characters may represent legitimate
   programming syntax rather than export artefacts.

3. Markdown code fence detection does not identify
   every form of embedded technical content.

4. The absence of detected risk indicators does not
   guarantee that a document is safe to decode.

5. Escaped quotation marks remain unresolved.

6. Paragraph segment counts do not establish
   semantic paragraph quality.

7. The inspected candidate sample was limited.

8. Character count retention does not establish
   semantic information preservation.

9. Independent validation verifies transformation
   consistency rather than semantic correctness.

10. Performance measurements are preliminary and
    based on a small number of local executions.

11. The pipeline currently processes records in
    memory and has not been tested at full
    EnterpriseRAG-Bench scale.

12. Retrieval quality improvements have not yet
    been measured.

13. Independent validation is not yet integrated
    into an automated regression testing suite.

Version 2 must therefore remain experimental until
further evaluation supports its adoption.

---

## 20. Cost and Deployment

| Component | Additional Cost |
|---|---:|
| Python normalisation scripts | $0.00 AUD |
| Dataset processing | $0.00 AUD |
| External APIs | $0.00 AUD |
| Cloud infrastructure | $0.00 AUD |
| Additional software | $0.00 AUD |
| Total additional expenditure | $0.00 AUD |

All normalisation operations were performed locally.

Existing hardware, electricity and internet access
are excluded from additional project expenditure.

No paid services, subscriptions, free trials or
credit card registrations were required.

---

## 21. Implementation Status

### Completed

- [x] Basic document normalisation.
- [x] Version 1 performance measurement.
- [x] Version 1 reproducibility verification.
- [x] Version 1 independent validation.
- [x] Escaped character profiling.
- [x] Heuristic detection experiments.
- [x] Aggressive decoding simulation.
- [x] Candidate sample inspection.
- [x] Conservative safety filter testing.
- [x] Advanced normalisation implementation.
- [x] Version 2 execution.
- [x] Version 2 file integrity verification.
- [x] Version 2 reproducibility verification.
- [x] Version 2 independent record-level validation.

### Subsequent completed milestones

- [x] Metadata extraction.
- [x] Code-aware heading detection.

### Upcoming

- [ ] Automated normalisation regression tests.
- [ ] Extended plain-text structure detection.
- [x] Token-based document chunking.
- [x] Recursive chunking.
- [x] Structure-aware chunking.
- [ ] Chunk size experimentation.
- [ ] Embedding generation for the enterprise corpus.
- [ ] Enterprise vector indexing.
- [ ] Hybrid retrieval.
- [ ] Normalisation ablation study.
- [ ] Retrieval quality evaluation.

---

## 22. Conclusion

The document normalisation pipeline establishes a
reproducible and traceable foundation for enterprise
document ingestion.

Version 1 provides a conservative processing baseline.

Version 2 introduces experimental heuristic-based
newline decoding with technical content safeguards.

The advanced pipeline modified 108 of 1,000 documents,
restored 15,077 newline characters and generated
2,979 additional potential paragraph boundaries.

Independent validation completed with zero errors.

Both dataset versions are preserved to support
controlled downstream retrieval experiments.

Metadata extraction has since been implemented and validated
for both normalisation versions.

Token-aware document chunking is completed and validated.
The next development stage is enterprise embedding generation.

Status updated: 25 December 2026.

See [METADATA_REPORT.md](METADATA_REPORT.md) for the
subsequent metadata extraction results.

---

Report date: 24 December 2026

Project: Enterprise Search & RAG System

Phase: Advanced Retrieval and Document Processing

Status: Normalisation implemented and technically validated
