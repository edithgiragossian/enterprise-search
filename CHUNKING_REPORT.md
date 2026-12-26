# Enterprise Document Chunking Report

Date: 25 December 2026

## 1. Objective

Implement and compare three token-aware document chunking
strategies using 1,000 EnterpriseRAG-Bench Confluence documents.

## 2. Implementations

- chunk_documents.py: fixed-token chunking.
- recursive_chunk_documents.py: recursive boundary-aware chunking.
- structure_chunk_documents.py: section-aware recursive chunking.
- validate_chunks.py: automated dataset integrity validation.

All implementations use the locally cached BGE tokenizer.

## 3. Experimental configurations

| Configuration | Content tokens | Overlap tokens |
|---|---:|---:|
| A | 128 | 32 |
| B | 256 | 50 |
| C | 384 | 64 |
| D | 480 | 64 |

Fixed-token chunking uses exact source-token overlap.
Recursive and structure-aware chunking use adaptive overlap
up to the configured maximum.

## 4. Experimental results

| Strategy | Version | Config | Chunks | Time (s) | Size (MiB) |
|---|---|---|---:|---:|---:|
| Fixed | V1 | A | 25768 | 18.10 | 35.37 |
| Fixed | V1 | B | 12164 | 15.21 | 22.22 |
| Fixed | V1 | C | 7999 | 14.53 | 18.05 |
| Fixed | V1 | D | 6265 | 13.85 | 16.07 |
| Fixed | V2 | A | 25435 | 18.03 | 35.05 |
| Fixed | V2 | B | 11999 | 15.17 | 22.05 |
| Fixed | V2 | C | 7898 | 14.39 | 17.94 |
| Fixed | V2 | D | 6185 | 13.74 | 15.97 |
| Recursive | V1 | B | 14702 | 142.24 | 24.49 |
| Recursive | V1 | C | 9257 | 151.40 | 19.20 |
| Recursive | V2 | B | 14748 | 96.38 | 24.55 |
| Recursive | V2 | C | 9247 | 94.82 | 19.20 |
| Structure | V2 | B | 19682 | 75.00 | 32.90 |
| Structure | V2 | C | 16164 | 70.67 | 28.48 |

Total experimental datasets: 14.
Total chunks across experiments: 187513.

These are alternative representations of the same development
corpus, not 187513 independent source documents.

## 5. Automated validation

All 14 datasets passed the reusable validation script.

- Source text preservation.
- Document and chunk hash verification.
- Metadata preservation.
- Deterministic chunk identities.
- Independent token counting.
- Model token-budget enforcement.
- Document coverage and chunk progression.
- Overlap validation.
- Recorded section-boundary validation.
- Cross-dataset chunk ID uniqueness.

Total validated chunks: 187513.
Globally unique chunk IDs: 187513.
Maximum observed model input: 482 tokens.
Model token limit: 512 tokens.

Fixed-token Configuration B was also independently
verified and reproduced byte-for-byte for V1 and V2.

## 6. Short-chunk analysis

| Strategy | Config | Below 16 | Below 32 | Below 64 |
|---|---|---:|---:|---:|
| Fixed V2 | B | 0.00% | 0.00% | 0.38% |
| Fixed V2 | C | 0.00% | 0.00% | 0.00% |
| Recursive V2 | B | 0.00% | 0.00% | 0.12% |
| Recursive V2 | C | 0.00% | 0.02% | 0.04% |
| Structure V2 | B | 4.52% | 7.97% | 19.76% |
| Structure V2 | C | 5.47% | 9.69% | 23.88% |

Structure-aware chunking preserves detected sections but
introduces potential fragmentation through very short chunks.

V2 structure-aware processing identified 11809 sections
across 1000 documents, including 727 documents with headings.

Heading metadata coverage:
- Configuration B: 70.39%.
- Configuration C: 76.10%.

## 7. Initial embedding baseline

Selected dataset: fixed_v2_B.jsonl.

- 1000 source documents.
- 11999 chunks.
- 256-token content budget.
- 50-token overlap.
- 248.05 average content tokens.
- 384-dimensional embeddings generated and validated.

This is a provisional engineering baseline, not a
retrieval-quality winner.

## 8. Reproduction

Run from the project root with the virtual environment active.

    for version in v1 v2; do
        for config in A B C D; do
            python chunk_documents.py --version "$version" --config "$config" || exit 1
        done
    done

    for version in v1 v2; do
        for config in B C; do
            python recursive_chunk_documents.py --version "$version" --config "$config" || exit 1
        done
    done

    python structure_chunk_documents.py --version v2 --config B
    python structure_chunk_documents.py --version v2 --config C
    python validate_chunks.py

## 9. Limitations

- Retrieval accuracy has not yet been evaluated.
- Section and sentence detection are heuristic.
- Structure-aware sections use a flat hierarchy.
- Short-chunk fragmentation requires later evaluation.
- Timing results are individual preprocessing measurements.
- Automated validation is not proof of semantic correctness.
- Full synthetic edge-case tests remain outstanding.
- Byte-for-byte reproducibility was established for fixed B only.
- Title and section metadata are not yet included in embeddings.

## 10. Status

All three chunking implementations completed.
All 14 experimental datasets validated.
Enterprise embedding generation and indexing are complete. Next milestone: BM25 keyword retrieval.

Additional expenditure: AUD 0.00.
