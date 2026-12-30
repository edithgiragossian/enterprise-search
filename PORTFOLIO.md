# Enterprise Search & RAG — Portfolio case study

**Edith Giragossian | Independent AI engineering portfolio project**

## Project in one paragraph

Built a locally executed enterprise search and retrieval-augmented
generation prototype from document preprocessing through an interactive
application. Implemented dense retrieval with BGE embeddings and Qdrant,
persistent BM25 keyword search, weighted reciprocal rank fusion,
cross-encoder reranking, token-aware evidence selection and structured
local Qwen inference. Exposed the pipeline through a single-worker
FastAPI backend and isolated Streamlit frontend with source provenance,
advisory citation auditing and process-local monitoring. Evaluated
retrieval and generation on a frozen held-out set and documented the
substantial difference between retrieval and answer quality.

## Engineering results

| Measure | Result |
|---|---:|
| Documents profiled | 5,000 |
| Indexed development corpus | 1,000 documents / 11,999 chunks |
| Retrieval strategies | 4 |
| Distinct automated tests passed at checkpoint 21 | 565 |
| Held-out questions attempted | 18 |
| Top-20 distinct-document hit rate | 94.4% |
| Top-20 distinct-document macro recall | 90.5% |
| Structurally valid responses | 17/18 |
| Provisionally fully correct answers | 5/18 (27.8%) |
| Provisionally fully supported generated claims | 12/23 (52.2%) |
| Median end-to-end time, all held-out attempts | 11.98 seconds |
| Additional paid software/API expenditure | AUD 0.00 |

The held-out set is small, returned depths are based on no more than
20 reranked chunks, and semantic judgments are a provisional assistant
rubric review, not independent human adjudication. Latency is sequential
on the tested Intel iMac, not a concurrency benchmark. Electricity,
hardware and existing internet costs are excluded. The documentation
does not claim production readiness or an industry benchmark ranking.

## Resume bullets (suggested wording)

- Built a local enterprise retrieval and RAG pipeline indexing 11,999
  document chunks, combining BGE embeddings, Qdrant, BM25, reciprocal
  rank fusion and MiniLM cross-encoder reranking.
- Integrated quantized Qwen inference with token-budgeted context,
  structured citations, FastAPI and Streamlit, including lifecycle
  management, privacy-preserving monitoring and a local launcher.
- Established a reproducible evaluation workflow with 565 passing
  automated tests and 90.5% macro document recall on an 18-question
  frozen held-out set; analyzed answer completeness and citation
  grounding failures as separate quality dimensions.

Use the metrics with their denominators and evaluation caveats in
interviews. Do not describe the test suite as 100% code coverage, the
system as 94.4% answer-accurate, or the provisional review as independent.

## Five-minute demonstration

This walkthrough assumes the original prepared Intel macOS installation.
No new held-out evaluation is necessary.

1. Launch `start_enterprise.command` or run
   `.venv/bin/python local_deploy.py launch` from the repository root.
2. Visit http://127.0.0.1:8501. Choose **Document search**, request
   five results and search for "What are the model deployment requirements?"
   Explain ranked passages, scores and source provenance.
3. Switch to **AI answer**, ask the same development/demo question and
   inspect the generated claims, citations and exact source excerpts.
   Check the claims against the source; do not promise a correct response.
4. Open **System monitoring**, refresh and explain request outcomes,
   latency and engine readiness. Visit http://127.0.0.1:8000/docs to
   show the API contract if useful.
5. Show the final evaluation report and the architecture diagram.
   Explain why strong retrieval did not guarantee correct or complete
   answers. Stop the launcher with Control-C.

Optional screenshots for a portfolio: search results, claims/source
review, and system monitoring. Capture only actual application screens;
remove any sensitive query or source data from public documentation.
These screenshots are not included in this checkpoint.

## Interview talking points

**Why hybrid retrieval?** Dense retrieval handles semantic similarity;
BM25 emphasizes exact words and technical identifiers. Weighted rank
fusion combines rankings without requiring score calibration. Neural
reranking adds query-passage relevance at additional latency cost.

**Why select and budget evidence?** The local model has finite context
and a smaller practical prompt limit. Ranked evidence must be packed
without letting duplicates consume the budget. Exact prompt token
counting reserves room for output.

**Why a local quantized generator?** Local execution avoids paid
inference services and minimizes external data exposure. The smaller
model and constrained prompt budget introduce quality limitations.
A valid JSON response is not necessarily complete, correct or grounded.

**How are citations checked?** Citation identifiers resolve to selected
chunks; advisory excerpts preserve exact text spans. Lexical/NLI
experiments were investigated, but no unreliable semantic score was
promoted to an automatic truth gate.

**Why the single worker?** Shared local model and index resources need
controlled thread ownership and predictable resource use. A request
gate refuses overlap instead of building an unbounded queue.
This is a deliberate trade-off, not a throughput claim.

**How did you evaluate without leakage?** Development data supported
configuration experiments. The final configuration and source
fingerprints were frozen before the 18 reserved questions were read.
Each question had one attempt; the failed generation remained in
the denominator. Do not tune using these results.

**What would you improve next?** Diagnose development-set evidence
coverage, compare chunking and candidate settings, evaluate stronger
local generation and evidence-aware abstention, and use a new
untouched set with independent review. Separately measure concurrent
load, access control, deployment reproducibility and operational security.

## Evidence and source documents

- [Architecture](ARCHITECTURE.md)
- [Full README and reproduction instructions](README.md)
- [Retrieval benchmarks](HYBRID_REPORT.md) and [reranking](RERANKING_REPORT.md)
- [Development RAG experiments](DEVELOPMENT_RAG_REPORT.md)
- [Citation audit](CITATION_AUDIT_REPORT.md)
- [Final held-out evaluation](FINAL_EVALUATION_REPORT.md)
- [API](API_REPORT.md), [frontend](FRONTEND_REPORT.md), [monitoring](MONITORING_REPORT.md)
- [Local deployment](DEPLOYMENT_REPORT.md)

Repository: https://github.com/edithgiragossian/enterprise-search
