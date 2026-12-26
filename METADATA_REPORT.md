# Enterprise Document Metadata Extraction Report

## 1. Overview

Implemented a reproducible metadata extraction pipeline
for the EnterpriseRAG-Bench development corpus.

The pipeline enriches both normalisation versions while
preserving document text, identity and source lineage.

## 2. Dataset

- Source: EnterpriseRAG-Bench v1.0.0
- Document source: Confluence
- Unique development documents: 1,000
- Normalisation versions: V1 and V2
- Total enriched records: 2,000
- Embedding model: BAAI/bge-small-en-v1.5
- Model token limit: 512
- Metadata schema version: 1

## 3. Implementation

Implementation file: extract_metadata.py

Capabilities:

- Deterministic title extraction
- Filename-like title detection
- ISO date candidate extraction
- Rule-based multi-label document classification
- Code-aware section heading detection
- One-based heading line positions
- Word, token, line and paragraph statistics
- Document token-limit detection
- SHA-256 content integrity validation
- Manifest-based document identity validation
- Cross-version consistency validation
- Deterministic JSONL generation
- Offline tokenizer loading

## 4. Metadata Extraction Results

| Metric | V1 | V2 |
|---|---:|---:|
| Documents | 1,000 | 1,000 |
| Unique document IDs | 1,000 | 1,000 |
| Words | 1,242,614 | 1,252,140 |
| Tokens | 2,460,327 | 2,428,294 |
| Average tokens | 2460.33 | 2428.29 |
| Lines | 138,821 | 153,898 |
| Paragraph segments | 29,642 | 32,623 |
| Documents with headings | 625 | 727 |
| Total headings | 9,223 | 10,809 |
| Markdown headings | 4,705 | 4,728 |
| Colon heading candidates | 4,518 | 6,081 |
| Complete code blocks | 324 | 324 |
| Unclosed code fences | 0 | 0 |
| Documents exceeding 512 tokens | 961 | 961 |
| Processing time (seconds) | 4.49 | 4.39 |
| Throughput (documents/sec) | 222.66 | 227.95 |

Token counts include model special tokens.
Processing times exclude tokenizer initialisation.

## 5. Document Classification

Twenty title-based classification rules were implemented.

| Classification result | Documents |
|---|---:|
| Single type candidate | 579 |
| Multiple type candidates | 46 |
| No type candidate | 375 |
| Total | 1,000 |

Candidate classification coverage: 62.50%.

The most frequently detected categories were:

- Playbook: 263
- Runbook: 86
- Guide: 47
- Postmortem: 33
- PRD: 29

Multiple candidate types are preserved.
Unclassified documents remain eligible for ingestion.

Classification coverage is not classification accuracy.

## 6. Title and Date Extraction

- Matching V1 and V2 titles: 1,000
- Different titles: 0
- Filename-like titles: 1
- Titles containing valid date candidates: 30

Title dates are not assumed to represent creation dates.
Unknown authors, document dates and source URLs remain null.

## 7. Structural Improvements

Compared with V1, advanced normalisation produced:

- 15,077 additional detectable lines
- 2,981 additional paragraph segments
- 1,586 additional heading candidates
- 102 additional documents with detected headings
- 32,033 fewer tokenizer tokens

Heading coverage increased from 62.5% to 72.7%.

The paragraph definition used here permits whitespace
on blank lines. This differs from the exact double-newline
definition used in the earlier normalisation experiment.

These results demonstrate improved structural visibility,
not verified retrieval accuracy or semantic correctness.

## 8. Validation and Reproducibility

Both versions passed internal and independent validation.

Verified:

- Document counts and unique identities
- Original metadata preservation
- Document text preservation
- Content hashes
- Heading source positions
- Cross-version title and classification consistency
- Cross-version source lineage
- Byte-identical output after repeated execution

V1 output SHA-256:

82e1c7d99222ab73870a714bc0d2988700bfcbe9e0892d08417dc2ddf1404925

V2 output SHA-256:

7d3370a568cf2ffb28629b58162d44f93db67b5583ac215f6e2232bdb1529b1a

## 9. Reproduction

Activate the existing Python virtual environment and run:

    python extract_metadata.py

Generated files:

- data/processed/enriched_documents_v1.jsonl
- data/processed/enriched_documents_v2.jsonl

Generated datasets are excluded from Git.

## 10. Limitations

- Document classification uses heuristic title rules.
- Heading detection is not a complete Markdown parser.
- Plain-text heading detection is deferred.
- Heading precision and recall have not been measured.
- Independent validation does not recalculate tokenizer counts.
- Validation checks were executed locally, not retained as an automated test suite.
- Performance measurements are from one reported run per version.
- Retrieval improvements have not yet been established.
- The development corpus is evidence-enriched and is not
  representative of the entire benchmark.
- The current implementation retains records in memory.

## 11. Next Milestone

Token-aware document chunking, enterprise embedding and vector indexing are completed and validated. The next milestone is BM25 keyword retrieval.

Since 96.1% of development documents exceed the model's
512-token limit, chunking is necessary to preserve content
without embedding-model truncation.

Future experiments will compare chunk sizes, overlap,
structure-aware boundaries and retrieval quality.

## 12. Cost

All metadata extraction and validation operations were
performed locally using existing dependencies and cached
model assets.

Additional project expenditure: AUD $0.00.

Report date: 24 December 2026
