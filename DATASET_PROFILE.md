
# Enterprise Dataset Profiling Report

## 1. Overview

This report documents the initial data profiling and validation
performed on the EnterpriseRAG-Bench dataset as part of the
Enterprise Search project.

The objective is to understand document quality, formatting
variations, document lengths, and embedding model compatibility
before implementing the advanced ingestion and chunking pipeline.

## 2. Dataset Information

| Property | Value |
|---|---|
| Dataset | EnterpriseRAG-Bench |
| Dataset version | v1.0.0 |
| Source | Confluence |
| Archive | confluence_slice_0001.zip |
| Document format | Plain text (.txt) |
| Total documents | 5,000 |
| Compressed archive size | Approximately 22 MB |
| Extracted disk usage | Approximately 58 MB |
| Dataset integrity | SHA-256 verified |
| Profiling date | 2026-12-20 |

Official dataset repository:

https://github.com/onyx-dot-app/EnterpriseRAG-Bench

## 3. Profiling Environment

| Component | Specification |
|---|---|
| Computer | iMac 27-inch (2020) |
| Processor | Intel Core i7, 3.8 GHz, 8 cores |
| Memory | 32 GB RAM |
| Operating system | macOS Sonoma 14.6.1 |
| Architecture | x86_64 |
| Python | 3.12.10 |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Maximum sequence length | 512 tokens |
| Execution environment | Local CPU |
| Profiling script | profile_dataset.py |

All profiling operations were performed locally without paid
APIs or cloud infrastructure.

## 4. Profiling Methodology

The Python profiling script performs the following operations:

1. Discover all text documents in the dataset directory.
2. Validate document filename patterns.
3. Extract original dataset document identifiers.
4. Validate UTF-8 encoding.
5. Detect empty or unreadable documents.
6. Identify duplicate document ID occurrences.
7. Measure character and word counts.
8. Detect Markdown-style headings.
9. Detect literal escaped newline and quotation characters.
10. Calculate token counts using the BGE tokenizer.
11. Identify documents exceeding the model sequence limit.
12. Measure total document profiling duration.

The script operates in read-only mode and does not modify
the original documents or vector database.

## 5. Dataset Quality Results

| Metric | Result |
|---|---:|
| Total documents | 5,000 |
| Valid non-empty documents | 5,000 |
| Empty documents | 0 |
| UTF-8 encoding errors | 0 |
| File read errors | 0 |
| Invalid filenames | 0 |
| Unique document IDs | 5,000 |
| Duplicate document ID occurrences | 0 |
| Basic document validation rate | 100% |

### Findings

All documents passed the implemented basic validation checks.

No documents currently require removal due to empty content,
encoding errors, unreadable files, invalid filenames, or
duplicate document identifiers.

Unique document identifiers do not necessarily guarantee
unique document content.

## 6. Document Formatting Analysis

| Formatting characteristic | Documents | Percentage |
|---|---:|---:|
| Markdown headings detected | 1,304 | 26.08% |
| No Markdown headings detected | 3,696 | 73.92% |
| Escaped newlines detected | 1,079 | 21.58% |
| Escaped quotation marks detected | 1,047 | 20.94% |

Formatting categories may overlap.

The presence of escaped characters does not automatically
indicate corrupted content. Some escaped characters may
belong to legitimate code or configuration examples.

### Manual Document Inspection

Four representative document samples were manually inspected.

| Document type | Observed structure |
|---|---|
| Technical guide | Plain-text headings, lists, YAML configuration |
| Architecture decision record | Escaped formatting, JSON examples, tables |
| Engineering postmortem | Markdown headings and bullet points |
| Incident report | Consecutive paragraphs and timestamped events |

All four inspected documents contained their title on the
first line.

This convention has not yet been validated across the
entire dataset.

### Engineering Implications

The ingestion pipeline should support:

- Markdown heading detection.
- Plain-text section detection.
- Conditional text normalisation.
- Preservation of code and configuration examples.
- Recursive chunking for unstructured documents.
- Original document identifier preservation.
- Document title and section metadata extraction.

## 7. Document Length Statistics

| Metric | Characters | Words | Tokens |
|---|---:|---:|---:|
| Minimum | 104 | 7 | 54 |
| Maximum | 24,881 | 3,457 | 8,030 |
| Average | 9,829.17 | 1,288.25 | 2,574.60 |
| Median | 9,635.50 | 1,246.00 | 2,529.00 |

Estimated dataset totals:

- Approximately 49.15 million characters.
- Approximately 6.44 million words.
- Approximately 12.87 million raw tokens.

These estimates are calculated using the reported averages.

Token counts include model special tokens and were measured
without truncation or text normalisation.

## 8. Embedding Model Compatibility

The BAAI/bge-small-en-v1.5 embedding model supports a
maximum input sequence length of 512 tokens.

| Metric | Result |
|---|---:|
| Maximum model sequence length | 512 |
| Documents exceeding limit | 4,913 |
| Documents within limit | 87 |
| Percentage exceeding limit | 98.26% |
| Percentage within limit | 1.74% |
| Average document token count | 2,574.60 |
| Maximum document token count | 8,030 |

### Key Finding

98.26% of documents exceed the embedding model's maximum
sequence length.

The average document is approximately five times larger
than the model's input capacity.

Embedding complete documents without chunking would risk
significant information loss through input truncation.

This provides empirical evidence for implementing a
document chunking pipeline.

## 9. Profiling Performance

| Metric | Result |
|---|---:|
| Documents analysed | 5,000 |
| Profiling duration | 23.32 seconds |
| Average throughput | 214.41 documents/second |

Throughput calculation:

5,000 / 23.32 = 214.41 documents/second

The measured duration includes document reading, validation,
pattern detection, tokenisation, and statistics collection.

Tokenizer initialisation and initial file discovery are
excluded from the measured duration.

This measurement represents dataset profiling performance,
not embedding generation or retrieval performance.

## 10. Chunking Experiment Design

The following configurations will be investigated during
retrieval benchmarking.

| Experiment | Chunk size | Overlap |
|---|---:|---:|
| A | 128 tokens | 32 tokens |
| B | 256 tokens | 50 tokens |
| C | 384 tokens | 64 tokens |
| D | 480 tokens | 64 tokens |

These values represent proposed content-token budgets.

Final model inputs must remain within the 512-token limit,
including special tokens and any additional title or
section context.

### Implemented Chunking Strategies

- Fixed-size token-based chunking.
- Recursive chunking.
- Structure-aware chunking.

The optimal configuration will be selected using measured
retrieval quality, processing performance, storage
requirements, and latency.

No final chunk size has been selected.

## 11. Proposed Ingestion Architecture

    Raw enterprise documents
              |
              v
    Document loading
              |
              v
    Data validation
              |
              v
    Conditional text normalisation
              |
              v
    Metadata extraction
              |
              v
    Document structure detection
              |
              v
    Document chunking
              |
              v
    Token length validation
              |
              v
    Embedding generation
              |
              v
    Qdrant vector database

This architecture was proposed during dataset profiling.
Normalisation and metadata extraction have since been
implemented. Chunking, enterprise embedding and vector indexing are complete.

## 12. Proposed Metadata Schema

Each indexed chunk should preserve the following information:

| Field | Purpose |
|---|---|
| document_id | Original dataset document identifier |
| source | Original enterprise data source |
| title | Document title |
| section | Associated document section, when available |
| chunk_index | Position of the chunk within the document |
| file_type | Original document format |
| text | Searchable chunk content |

This metadata will support document traceability, filtering,
retrieval evaluation, and future RAG citations.

## 13. Reproducing the Profiling Experiment

From the project root directory, activate the existing
Python virtual environment:

    source .venv/bin/activate

Run the profiling script:

    python profile_dataset.py

The script requires the extracted Confluence dataset at:

    data/raw/confluence/

It also requires the locally cached BGE tokenizer.

The original dataset is excluded from Git version control
to avoid uploading large raw data files.

## 14. Limitations

- Only the first Confluence slice has been analysed.
- Results do not represent the complete EnterpriseRAG-Bench dataset.
- Manual structure inspection was limited to four documents.
- Escaped-character detection does not distinguish every
  legitimate code example from inconsistent serialisation.
- Duplicate document content has not been investigated.
- Plain-text heading frequency has not been measured.
- Token counts were measured before text normalisation.
- Retrieval quality has not yet been evaluated on this dataset.
- Enterprise document embedding has not yet been performed.
- Profiling performance was measured using a single execution.

## 15. Next Steps

- [x] Download enterprise dataset slice.
- [x] Verify archive integrity.
- [x] Extract and validate 5,000 documents.
- [x] Perform manual document inspection.
- [x] Implement automated dataset profiling.
- [x] Analyse document quality and formatting.
- [x] Analyse embedding model compatibility.
- [x] Document profiling results.
- [x] Inspect evaluation questions and ground-truth references.
- [x] Create a reproducible evaluation-compatible dataset subset.
- [x] Implement text normalisation.
- [x] Implement metadata extraction.
- [x] Implement document chunking strategies.
- [ ] Generate enterprise document embeddings.
- [ ] Evaluate retrieval quality.
- [ ] Compare chunking configurations.

## 16. Cost and Infrastructure

All dataset preparation and profiling operations were
performed locally using existing hardware and open-source
software.

| Resource | Cost |
|---|---:|
| Enterprise dataset | $0.00 AUD |
| Python libraries | $0.00 AUD |
| Tokenizer usage | $0.00 AUD |
| External API usage | $0.00 AUD |
| Cloud infrastructure | $0.00 AUD |
| Total additional expenditure | $0.00 AUD |

## 17. Conclusion

Automated profiling successfully validated 5,000 enterprise
documents and identified significant variations in document
formatting and token lengths.

The finding that 98.26% of documents exceed the embedding
model's sequence limit establishes a measurable requirement
for document chunking.

These results provide the foundation for developing a robust,
reproducible, and measurable enterprise document ingestion
and retrieval pipeline.



## 18. Evaluation Dataset Coverage

**Analysis date:** 20 December 2026

The original EnterpriseRAG-Bench evaluation dataset contains
500 questions across multiple enterprise data sources.

Each question was checked against the 5,000 available
Confluence documents using its expected document IDs.

### Coverage Results

| Coverage category | Questions | Percentage |
|---|---:|---:|
| Fully covered | 61 | 12.20% |
| Partially covered | 53 | 10.60% |
| Uncovered | 356 | 71.20% |
| No expected document IDs | 30 | 6.00% |
| Total | 500 | 100.00% |

Only fully covered questions were selected for the initial
retrieval evaluation.

This ensures that all expected evidence documents are
available within the searchable corpus.

The coverage percentage represents dataset availability,
not retrieval accuracy.

---

## 19. Development Dataset Construction

**Implementation date:** 23 December 2026

**Script:** `build_dataset.py`

A smaller development corpus was constructed to reduce
computational requirements during repeated retrieval
and chunking experiments.

### Dataset Selection Strategy

| Parameter | Value |
|---|---:|
| Available documents | 5,000 |
| Eligible evaluation questions | 61 |
| Total expected document references | 129 |
| Unique required evidence documents | 128 |
| Additional randomly sampled documents | 872 |
| Final development corpus | 1,000 |
| Random seed | 42 |
| Percentage of available corpus selected | 20% |

The selection process preserves all required ground-truth
documents before randomly sampling additional documents.

Sampling is performed without replacement using a fixed
random seed and sorted document identifiers.

The original dataset remains unchanged.

### Dataset Manifest

Generated file:

`data/processed/development_manifest.json`

The manifest contains:

- Dataset name and version
- Source type
- Random seed
- Available document count
- Selected document count
- Unique document identifiers
- Relative document file paths

The manifest does not duplicate the original document
contents or contain evaluation answers.

Approximate manifest size: 225 KB.

### Manifest Integrity

SHA-256:

`9a3e4008279c98910baa4aedab08816b0d7b64082f8fd44a9f0dce2e0dcdb2ca`

The checksum was independently verified using the macOS
`shasum` utility.

Repeated execution of the dataset construction script
produced an identical manifest checksum.

### Validation Results

| Validation check | Result |
|---|---|
| Correct document count | PASSED |
| Required evidence preserved | PASSED |
| Unique selected document IDs | PASSED |
| Independent checksum verification | PASSED |
| Repeated execution reproducibility | PASSED |

---

## 20. Evaluation Dataset Splitting

**Implementation date:** 23 December 2026

**Script:** `split_evaluation.py`

The 61 eligible evaluation questions were divided into
development and held-out test sets.

The development set will be used for retrieval
experimentation and configuration optimisation.

The held-out test set will be reserved for final
performance evaluation.

Both evaluation sets use the same 1,000-document corpus.

### Split Configuration

| Parameter | Value |
|---|---:|
| Target development ratio | 70% |
| Target test ratio | 30% |
| Random seed | 42 |
| Candidate splits evaluated | 2,000 |
| Independent question groups | 60 |
| Groups sharing required evidence | 1 |

Questions sharing ground-truth document IDs are grouped
together before splitting.

Candidate splits are evaluated using split-size deviation
and question-category distribution.

### Final Split Results

| Measurement | Development | Held-out test |
|---|---:|---:|
| Questions | 43 | 18 |
| Percentage | 70.49% | 29.51% |
| Unique evidence documents | 89 | 39 |

### Question Category Distribution

| Question category | Development | Test | Total |
|---|---:|---:|---:|
| Basic | 13 | 5 | 18 |
| Semantic | 10 | 5 | 15 |
| Completeness | 8 | 3 | 11 |
| Constrained | 6 | 3 | 9 |
| Miscellaneous | 2 | 1 | 3 |
| Intra-document reasoning | 2 | 0 | 2 |
| Project related | 1 | 1 | 2 |
| Conflicting information | 1 | 0 | 1 |
| Total | 43 | 18 | 61 |

### Evaluation Separation

| Validation check | Result |
|---|---|
| Overlapping question IDs | 0 |
| Overlapping ground-truth document IDs | 0 |
| Missing eligible questions | 0 |
| Missing required evidence | 0 |
| Internal validation | PASSED |

Grouping questions by shared evidence reduces one
potential source of evaluation leakage.

Evaluation questions, gold answers and answer facts
must not be included in the searchable document index.

---

## 21. Evaluation File Integrity and Reproducibility

### Generated Evaluation Files

| File | Records | Approximate size |
|---|---:|---:|
| questions.jsonl | 500 | 747 KB |
| development_questions.jsonl | 43 | 107 KB |
| test_questions.jsonl | 18 | 48 KB |

All files are stored under `data/evaluation/`.

### Original Evaluation Dataset SHA-256

`f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905`

### Development Questions SHA-256

`ae3b9125f72d39c549c29e15a715b73ce568cc507a5ec1ea6ddb17345a64dd51`

### Held-Out Test Questions SHA-256

`72832b7683886d277bca857e9f1cb3c7fb8c23b04cc3ee1cf6209102a80fd9b1`

### Independent Verification

The following checks were completed successfully:

- Generated file existence verification
- Independent JSONL line-count verification
- Original evaluation file checksum verification
- Development evaluation file checksum verification
- Held-out evaluation file checksum verification
- Repeated execution of the evaluation splitting script

Both executions produced identical evaluation file
checksums and question distributions.

This demonstrates reproducibility under the current
input files, implementation and Python environment.

---

## 22. Dataset Preparation Pipeline

    Original EnterpriseRAG-Bench Dataset
                    |
                    v
         5,000 Confluence Documents
                    |
                    v
            Dataset Profiling
                    |
                    v
          Evaluation Coverage Analysis
                    |
                    v
            Deterministic Sampling
                    |
                    v
          1,000-Document Manifest
                    |
                    v
          Manifest Integrity Validation
                    |
                    v
           Evaluation Splitting
              /             \
             v               v
      43 Development     18 Held-Out
         Questions       Test Questions

The documents referenced by the manifest have since
completed normalisation and metadata extraction.
Chunking and enterprise embedding generation are complete.

---

## 23. Reproduction Instructions

From the project root, activate the existing Python
virtual environment:

    source .venv/bin/activate

Generate the development dataset manifest:

    python build_dataset.py

Generate the evaluation splits:

    python split_evaluation.py

Verify the manifest checksum:

    shasum -a 256 data/processed/development_manifest.json

Verify evaluation record counts:

    wc -l data/evaluation/*.jsonl

Verify evaluation file checksums:

    shasum -a 256 data/evaluation/*.jsonl

The original dataset files must already be available
in their expected local directories.

Generated data files remain excluded from Git through
the project .gitignore configuration.

---

## 24. Experimental Limitations

The current experimental dataset has several limitations:

- Only the first Confluence dataset slice is included.
- The development corpus contains 1,000 of the 5,000
  available documents.
- The corpus is deliberately enriched with required
  evaluation evidence.
- The evaluation dataset contains only 61 eligible questions.
- The held-out test set contains only 18 questions.
- Conflicting-information and intra-document reasoning
  questions are absent from the held-out test set.
- Category balancing is approximate.
- Ground-truth separation does not eliminate every
  possible form of evaluation leakage.
- Manifest checksums verify the manifest bytes, not
  the contents of every referenced document.
- Reproducibility has been demonstrated in the current
  environment, not across different Python versions.
- Results will not be directly comparable with the
  full EnterpriseRAG-Bench leaderboard.

No retrieval accuracy measurements have yet been
performed on the new development corpus.

---

## 25. Dataset Preparation Status

| Milestone | Status |
|---|---|
| Dataset acquisition | Completed |
| Original file integrity verification | Completed |
| Dataset extraction | Completed |
| Document profiling | Completed |
| Evaluation coverage analysis | Completed |
| Deterministic dataset sampling | Completed |
| Development manifest generation | Completed |
| Manifest integrity verification | Completed |
| Manifest reproducibility | Completed |
| Evaluation splitting | Completed |
| Ground-truth separation | Completed |
| Evaluation integrity verification | Completed |
| Evaluation reproducibility | Completed |
| Document normalisation | Completed |
| Metadata extraction | Completed |
| Document chunking | Completed and validated |
| Enterprise embedding generation | Completed |
| Enterprise vector indexing | Completed |
| Advanced retrieval benchmarking | Pending |

### Cost Summary

All dataset preparation, sampling, validation and
evaluation splitting operations were performed locally.

- Paid APIs: None
- Cloud services: None
- Additional software purchases: None
- Additional expenditure: AUD $0.00

### Next Engineering Milestone

Step 20: Enterprise embedding generation and indexing.

Status updated: 25 December 2026.

See [NORMALISATION_REPORT.md](NORMALISATION_REPORT.md)
and [METADATA_REPORT.md](METADATA_REPORT.md) for subsequent
implementation results.

