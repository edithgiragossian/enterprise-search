
# Local LLM Integration — Technical Report

## 1. Executive Summary

- Project: Enterprise Search & RAG System
- Milestone: Step 24 — Local LLM Integration
- Date: 28 December 2026
- Status: Implementation and validation completed
- Deployment environment: Local Intel macOS
- Additional software and API expenditure: AUD 0

This milestone introduces a reusable local language model inference
engine for the Enterprise Search & RAG System.

The implementation provides offline text generation, deterministic
generation settings, model integrity verification, context-window
management, structured response metadata, automated testing and
performance benchmarking.

The local generation engine will subsequently be integrated with
the existing hybrid retrieval and cross-encoder reranking pipeline.

## 2. Engineering Objectives

- Eliminate dependency on paid language model APIs.
- Support inference on existing Intel-based hardware.
- Maintain local control over enterprise document processing.
- Verify model identity and file integrity.
- Prevent context-window overflow.
- Provide configurable generation parameters.
- Implement predictable resource cleanup.
- Measure inference latency and memory consumption.
- Preserve existing retrieval functionality.
- Establish a reproducible baseline for RAG integration.

## 3. Hardware Environment

| Component | Configuration |
|---|---|
| Computer | Apple iMac 27-inch, 2020 |
| Operating system | macOS Sonoma 14.6.1 |
| Architecture | x86_64 |
| Processor | Intel Core i7-10700K |
| Base CPU frequency | 3.8 GHz |
| Physical CPU cores | 8 |
| Logical CPU cores | 16 |
| Installed RAM | 32 GiB |
| Graphics | AMD Radeon Pro 5500 XT |
| Graphics memory | 8 GB |
| CPU instruction support | AVX2 and FMA |
| Python version | 3.12.10 |

The baseline uses CPU inference to maintain a predictable
configuration on the available Intel hardware.

GPU acceleration has not been benchmarked.

## 4. Model Selection

### 4.1 Selected Model

| Property | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Architecture | Qwen2 |
| Model repository | Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| Licence | Apache 2.0 |
| Model format | GGUF v3 |
| Quantisation | Q4_K_M |
| Runtime-reported parameters | Approximately 1.78 billion |
| Transformer blocks | 28 |
| Hidden dimension | 1536 |
| Vocabulary size | 151936 |
| Native context window | 32768 tokens |
| Configured context window | 4096 tokens |
| Model file size | 1117320736 bytes |
| Model file size in MiB | 1065.56 |

The published model name identifies the 1.5B model family.
The runtime reports approximately 1.78 billion parameters.

The smaller quantised model was selected as an initial
CPU-compatible baseline rather than assuming that a larger model
would provide an acceptable latency and memory trade-off.

### 4.2 Selection Rationale

- Open model weights.
- Apache 2.0 licensing.
- No paid inference API requirement.
- Compatibility with llama.cpp.
- Relatively small model storage requirements.
- Instruction-following capabilities.
- Configurable context window.
- Feasible CPU inference on existing hardware.

The selected model is a provisional engineering baseline.
Its enterprise question-answering quality has not yet been
established through formal evaluation.

## 5. Runtime and Dependencies

### 5.1 Runtime

The inference runtime is llama-cpp-python, which provides Python
bindings for llama.cpp.

The installed runtime version is 0.3.16.

### 5.2 Additional Dependencies

| Package | Version |
|---|---|
| llama_cpp_python | 0.3.16 |
| cmake | 3.31.6 |
| ninja | 1.11.1.4 |
| diskcache | 5.6.4 |

The existing PyTorch, NumPy, Transformers and Sentence Transformers
versions were preserved.

Dependency inspection confirmed:

- Four additional packages.
- No existing package removals.
- No existing package version changes.
- No broken declared dependency requirements.

The requirements.txt file was synchronised using:

    python -m pip freeze > requirements.txt

Dependency health was verified using:

    python -m pip check

Result:

    No broken requirements found.

### 5.3 Native Build Configuration

The runtime was compiled locally using the Intel macOS toolchain.

Requested build configuration:

    CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_NATIVE=ON -DCMAKE_OSX_ARCHITECTURES=x86_64" CMAKE_BUILD_PARALLEL_LEVEL=4 python -m pip install --verbose --no-cache-dir --no-binary=llama-cpp-python "llama-cpp-python==0.3.16"

The build used Apple Clang and native CPU optimisation.

The runtime also reported Apple Accelerate support.

### 5.4 Build Environment Limitations

The isolated build environment resolved its own build dependencies,
including CMake 4.5.2 and scikit-build-core 1.2.1.

These build-time versions differ from the CMake version installed
in the project virtual environment.

Metal support remained present in the compiled runtime despite
the requested GGML_METAL=OFF build configuration.

The exact cause of this discrepancy was not established.

The operational inference baseline explicitly disables GPU layer
offloading and KV-cache offloading.

Consequently, the implementation is described as CPU-configured
inference rather than a verified Metal-free binary.

The requirements file records the tested Python environment but
does not guarantee identical native builds across platforms.

## 6. Model Integrity and Reproducibility

### 6.1 Model Location

    models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf

### 6.2 Pinned Model Revision

    a615a81362316d7b9f5a7a9c4313adfdf9b54588

### 6.3 Expected SHA256

    6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e

The model download was verified before inference.

The integrity validation checks:

- Model file existence.
- GGUF file signature.
- GGUF format version.
- SHA256 checksum.
- Expected runtime version.
- Expected model architecture.
- Expected model identity.
- Expected quantisation metadata.

A mismatched or corrupted model file is rejected.

The model file is excluded from Git through .gitignore.

Model weights are not committed to the public repository.

A matching checksum establishes consistency with the pinned
artifact. It does not independently establish that the model is
secure, unbiased or factually reliable.

## 7. Implementation Architecture

### 7.1 Project Files

| File | Responsibility |
|---|---|
| verify_llm.py | Standalone model and runtime verification |
| local_llm.py | Reusable local inference engine |
| test_local_llm.py | Automated unit and integration tests |
| benchmark_local_llm.py | Controlled inference benchmarking |
| LOCAL_LLM_REPORT.md | Technical documentation |
| requirements.txt | Python dependency snapshot |

### 7.2 Inference Pipeline

    User request
        |
        v
    Input validation
        |
        v
    Generation configuration validation
        |
        v
    Qwen prompt formatting
        |
        v
    Prompt tokenisation
        |
        v
    Context-window budget validation
        |
        v
    Local GGUF inference
        |
        v
    Response validation
        |
        v
    Structured response and performance metadata

### 7.3 Reusable Engine

The LocalLLMEngine class encapsulates model loading,
prompt processing, inference and resource management.

Primary interfaces include:

- model_info()
- count_prompt_tokens()
- context_budget()
- generate()
- close()

The engine supports Python context-manager usage.

Model access is protected by a reentrant lock.

This serialises access to the underlying inference engine.
Concurrent request throughput has not yet been evaluated.

## 8. Generation Configuration

### 8.1 Engine Defaults

| Parameter | Default |
|---|---|
| Context window | 4096 |
| CPU threads | 8 |
| Batch size | 256 |
| GPU layers | 0 |
| KV-cache offloading | Disabled |
| Memory mapping | Enabled |
| Memory locking | Disabled |
| Maximum generated tokens | 256 |
| Temperature | 0.0 |
| Top-p | 0.9 |
| Top-k | 40 |
| Repetition penalty | 1.1 |
| Random seed | 42 |

Generation parameters are represented using an immutable
GenerationConfig object.

Invalid values, unsupported types and non-finite numeric
values are rejected.

The performance benchmark overrides the maximum generated
token setting to 128.

### 8.2 Prompt Formatting

The implementation uses the Qwen ChatML-style prompt format.

System and user messages are formatted explicitly before
tokenisation.

Reserved model control markers are rejected in externally
supplied message text.

The engine tokenises the complete formatted prompt rather
than estimating token usage from character or word counts.

Reserved-marker rejection is a defensive input validation
measure, not a complete prompt-injection defence.

## 9. Context-Window Management

The inference engine calculates the total requested token budget
before generation.

    Required tokens = Prompt tokens + Reserved completion tokens

A request is accepted only when the required token count does
not exceed the configured context window.

For a 4096-token context window and a 128-token generation
reservation, the maximum theoretical prompt budget is 3968 tokens.

The full formatted prompt, including system instructions and
message markers, must fit within that budget.

The implementation rejects oversized requests rather than
silently truncating supplied evidence.

### 9.1 Overflow Verification

A controlled request used:

- Context window: 512 tokens.
- Formatted prompt: 40 tokens.
- Reserved completion: 512 tokens.
- Required capacity: 552 tokens.

The engine correctly rejected the request.

Observed error:

    Error: Request requires 552 tokens but the context window supports 512 tokens.

This establishes the tested context-budget rejection behaviour.

It does not establish successful generation at every possible
context-window boundary.

## 10. Error Handling and Resource Management

The implementation defines specialised error categories:

- LocalLLMError
- ModelIntegrityError
- ModelInitialisationError
- ContextWindowError
- GenerationError

Defensive validation covers:

- Missing model files.
- Invalid GGUF headers.
- Incorrect model checksums.
- Unsupported runtime versions.
- Invalid generation settings.
- Empty or oversized messages.
- Context-window overflow.
- Missing completion choices.
- Invalid response types.
- Invalid token accounting.
- Unexpected completion reasons.
- Requests submitted after engine closure.

The model is reset before each generation request.

Resources are released through explicit close operations and
context-manager cleanup.

Repeated close operations are supported.

Model reset does not guarantee that the underlying runtime
will avoid all internal prompt-prefix caching.

## 11. Standalone Inference Verification

### 11.1 General Generation

A general technical question about retrieval-augmented
generation was submitted to the model.

The model returned a relevant explanation.

However, it returned one sentence despite being asked for two.
This is recorded as a minor instruction-following limitation.

### 11.2 Controlled Context Generation

Supplied evidence:

    Employees must submit expense claims within 30 days of the expense.

Question:

    Within how many days must employees submit expense claims?

Observed answer:

    Employees must submit expense claims within 30 days of the expense.

The model successfully reproduced the required policy value.

This is a controlled generation smoke test rather than a
comprehensive factuality evaluation.

### 11.3 Reusable Engine Measurements

| Metric | General generation | Controlled generation |
|---|---:|---:|
| Prompt tokens | 47 | 53 |
| Completion tokens | 39 | 14 |
| Total tokens | 86 | 67 |
| Total latency | 1595.18 ms | 749.36 ms |
| Effective tokens/sec | 24.46 | 18.69 |
| Peak process memory | 1834.93 MiB | 1836.15 MiB |
| Completion reason | stop | stop |

These measurements exclude model initialisation.

Effective throughput includes prompt processing and generation
overhead rather than isolated token decoding.

## 12. Automated Local LLM Testing

The local LLM test suite contains 94 automated tests.

| Test category | Tests |
|---|---:|
| Input validation | 16 |
| Generation configuration | 9 |
| Prompt formatting | 7 |
| Model integrity | 7 |
| Engine initialisation | 8 |
| Mocked generation | 30 |
| Real model integration | 17 |
| Total | 94 |

The suite combines isolated tests, mocked runtime behaviour
and actual local model inference.

Test command:

    python -m unittest discover -s . -p "test_local_llm.py" -v

Initial test execution:

    Ran 94 tests in 17.770s

    OK

All 94 tests passed.

The subsequent full regression run also passed all 94 tests.

Test counts describe the implemented test cases.
They are not a measurement of source-code coverage percentage.

## 13. Performance Benchmark Methodology

### 13.1 Benchmark Configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Quantisation | Q4_K_M |
| Runtime | llama-cpp-python 0.3.16 |
| Context window | 4096 |
| CPU threads | 8 |
| Batch size | 256 |
| GPU layers | 0 |
| Maximum generated tokens | 128 |
| Temperature | 0.0 |
| Top-p | 0.9 |
| Top-k | 40 |
| Repetition penalty | 1.1 |
| Random seed | 42 |
| Workloads | 4 |
| Repetitions per workload | 10 |
| Warmup requests | 4 |
| Measured requests | 40 |

### 13.2 Workload Design

Four synthetic enterprise context workloads were constructed.

| Workload | Target prompt tokens | Actual prompt tokens |
|---|---:|---:|
| Short | 128 | 118 |
| Medium | 512 | 509 |
| Long | 1024 | 1024 |
| Extended | 2048 | 2041 |

Each workload includes controlled policy evidence and
additional synthetic enterprise context.

The expected policy values differ between workloads.

The benchmark uses a seeded execution order and a shared
model instance.

Warmup measurements are excluded from measured workload
latency summaries.

The expected-answer check uses lexical matching of the
required number of days.

### 13.3 Recorded Metrics

- Prompt token count.
- Completion token count.
- Total token count.
- Context utilisation.
- Tokenisation latency.
- Generation latency.
- End-to-end request latency.
- Effective completion throughput.
- Peak process memory.
- Expected-answer matching.
- Completion reason.
- Exact answer repeatability.
- Model integrity before and after benchmarking.

Percentiles are calculated using linear interpolation.

## 14. Performance Benchmark Results

### 14.1 Latency

All latency measurements below are in milliseconds.

| Workload | Mean | P50 | P95 | P99 |
|---|---:|---:|---:|---:|
| Short | 1244.55 | 1243.13 | 1270.21 | 1284.28 |
| Medium | 2876.78 | 2858.81 | 2985.71 | 3018.87 |
| Long | 4763.12 | 4738.48 | 4924.29 | 4953.63 |
| Extended | 9552.04 | 9543.63 | 9986.25 | 10028.30 |

### 14.2 Effective Throughput

| Workload | Output tokens | Mean effective tokens/sec |
|---|---:|---:|
| Short | 23 | 18.50 |
| Medium | 28 | 9.75 |
| Long | 22 | 4.63 |
| Extended | 27 | 2.83 |

Effective throughput is calculated from generated tokens
divided by generation wall-clock duration.

The generation duration includes prompt processing.

These values must not be interpreted as isolated decoding
throughput.

### 14.3 Memory Consumption

| Metric | Value |
|---|---:|
| Initial process peak | 50.55 MiB |
| Peak after engine initialisation | 1435.55 MiB |
| Final process peak | 1937.15 MiB |
| Final process peak in GiB | 1.89 |
| Approximate proportion of installed RAM | 5.91% |

The reported memory metric is the cumulative process
resident-memory high-water mark.

It is not instantaneous memory usage or total system memory.

The benchmark does not include simultaneously loaded
retrieval and reranking engines.

### 14.4 Reliability

| Metric | Result |
|---|---:|
| Measured requests completed | 40/40 |
| Expected-answer matches | 40/40 |
| Expected-answer match rate | 100% |
| Workloads with exact answer repeatability | 4/4 |
| Natural completions | 40/40 |
| Generation limits reached | 0 |
| Model checksum unchanged | Yes |

The four workloads each produced one unique answer across
their ten measured repetitions.

The 100% expected-answer match rate describes controlled
lexical matching, not general enterprise QA accuracy.

### 14.5 Execution Summary

| Metric | Value |
|---|---:|
| Engine initialisation | 2771.87 ms |
| Model loading | 859.92 ms |
| Measured workload duration | 184.37 seconds |
| Total benchmark duration | 209.20 seconds |
| Measured requests | 40 |
| Warmup requests | 4 |

The complete benchmark took approximately 3 minutes
and 29 seconds.

## 15. Performance Analysis

### 15.1 Context Size and Latency

Mean latency increased from approximately 1.24 seconds
for the short workload to 9.55 seconds for the extended
workload.

The extended workload was approximately 7.67 times slower.

This demonstrates a substantial association between prompt
length and request latency in the tested configuration.

Completion lengths also differ between workloads, so the
benchmark does not isolate prompt length as the only variable.

### 15.2 Implications for RAG

Retrieving more evidence does not automatically produce
better answers.

Larger prompts can introduce:

- Additional prompt processing latency.
- Irrelevant evidence.
- Redundant document content.
- Reduced effective generation throughput.
- Greater context-window utilisation.

The future RAG pipeline should select relevant evidence
within an explicit token budget.

Retrieval depth and prompt context size should be treated
as separate engineering parameters.

### 15.3 Provisional RAG Configuration

| Parameter | Initial value |
|---|---|
| Semantic retrieval depth | 20 |
| Keyword retrieval depth | 20 |
| RRF smoothing constant | 60 |
| Reranking candidate depth | 20 |
| Retrieved chunks for consideration | 5 |
| Target total input prompt | 1024-1536 tokens |
| Maximum generated tokens | 128 |
| Context window | 4096 |
| Temperature | 0.0 |
| CPU threads | 8 |

These values are initial integration settings.

They are not established optimal parameters.

The final configuration must be selected using retrieval
quality, factuality, citation quality and latency evaluation.

## 16. Full Regression Testing

Following local LLM installation, all existing retrieval
test suites and the new generation test suite were executed
sequentially.

| Component | Passed | Duration |
|---|---:|---:|
| Semantic search | 20/20 | 4.862 seconds |
| BM25 keyword search | 45/45 | 8.974 seconds |
| Hybrid retrieval | 51/51 | 10.665 seconds |
| Cross-encoder reranking | 43/43 | 7.303 seconds |
| Local LLM | 94/94 | 17.706 seconds |
| Total | 253/253 | 49.510 seconds |

Regression result:

- Passed: 253.
- Failed: 0.
- Pass rate: 100%.

The combined duration is the sum of the reported suite
execution times and excludes additional shell overhead.

All tested component functionality remained operational
after the local inference runtime was installed.

End-to-end retrieval-to-generation integration remains
outside the scope of this milestone.

## 17. Security and Privacy Considerations

The local inference architecture avoids transmitting
generation requests to external language model APIs.

Implemented safeguards include:

- Pinned model revision.
- Model checksum verification.
- GGUF header validation.
- Runtime version validation.
- Reserved control-marker rejection.
- Input type and size validation.
- Context-window protection.
- Structured error handling.
- Explicit resource cleanup.
- Exclusion of model weights from Git.
- Exclusion of local datasets and generated artifacts from Git.

The following security capabilities remain future work:

- Enterprise authentication and authorisation.
- Document-level access control.
- Comprehensive prompt-injection mitigation.
- Sensitive information detection.
- Security audit logging.
- Dependency vulnerability assessment.
- Multi-user isolation.

Local execution alone does not guarantee enterprise
security or regulatory compliance.

## 18. Benchmark Artifact and Integrity

The benchmark results are stored locally at:

    data/evaluation/local_llm_benchmark.json

The saved report was successfully recovered after the
original Terminal session was closed.

The report contains benchmark configuration, model metadata,
individual measurements, workload summaries and limitations.

Report SHA256:

    fa76a46c682adff291c2d2de975cb8894fdd54e1a944cff6e76d5f9cdc8687a8

Model SHA256 before and after benchmarking:

    6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e

Model integrity remained unchanged throughout benchmarking.

The benchmark report is retained as a local generated
artifact under the ignored data directory.

The technical report records its fingerprint for future
integrity verification.

## 19. Reproduction Commands

All commands should be executed from the project root
using the configured Python virtual environment.

Activate the environment:

    source .venv/bin/activate

Verify dependencies:

    python -m pip check

Verify model and runtime:

    python verify_llm.py

Execute local inference:

    python local_llm.py --prompt "Explain enterprise search." --max-new-tokens 128 --json

Run the local LLM test suite:

    python -m unittest discover -s . -p "test_local_llm.py" -v

Run the performance benchmark:

    python benchmark_local_llm.py

Inspect the benchmark report fingerprint:

    shasum -a 256 data/evaluation/local_llm_benchmark.json

Reproducing the benchmark requires the pinned model artifact,
compatible runtime, project dependencies and suitable hardware.

Exact latency and memory measurements may vary across
machines and repeated executions.

## 20. Known Limitations

1. The selected language model is relatively small and may
   struggle with complex reasoning and long enterprise documents.

2. Benchmark workloads use synthetic policy evidence rather
   than independent EnterpriseRAG-Bench questions.

3. Expected-answer matching is lexical and does not verify
   every factual claim in generated responses.

4. Each workload contains only ten measured repetitions.
   P95 and P99 measurements are exploratory.

5. Requests are executed sequentially rather than concurrently.

6. Effective generation throughput includes prompt processing
   and is not isolated decoding throughput.

7. Memory measurements represent cumulative process peaks.

8. The benchmark excludes simultaneously loaded retrieval
   and reranking components.

9. Internal runtime prompt-prefix reuse may influence latency.

10. GPU acceleration has not been benchmarked.

11. Metal remains present in the compiled runtime despite
    the requested build configuration.

12. The Python dependency snapshot does not fully capture
    isolated native build dependencies.

13. Exact output repeatability is demonstrated only for the
    tested workloads and environment.

14. The full native 32768-token context window has not been
    evaluated.

15. Reserved control-marker validation does not provide
    comprehensive prompt-injection protection.

16. End-to-end RAG factuality, retrieval quality and citation
    accuracy remain unverified.

17. Formal source-code coverage has not been measured.

18. Production deployment and concurrent service behaviour
    remain outside the current milestone.

## 21. Cost Analysis

| Component | Additional expenditure |
|---|---:|
| Language model weights | AUD 0 |
| Inference runtime | AUD 0 |
| Python dependencies | AUD 0 |
| External inference APIs | AUD 0 |
| Cloud infrastructure | AUD 0 |
| Additional software/API total | AUD 0 |

The implementation uses existing hardware and locally
executed open-source software.

Electricity, internet access and existing hardware costs
are excluded from the additional software/API expenditure.

No paid inference service or cloud subscription is required
for the tested implementation.

## 22. Milestone Conclusion

The local LLM inference component has been implemented,
validated and benchmarked successfully.

Key achievements:

- Verified quantised local language model.
- CPU-configured inference on Intel macOS.
- Reusable Python inference engine.
- Explicit prompt token accounting.
- Context-window overflow protection.
- Structured generation responses.
- Model integrity verification.
- 94 automated local LLM tests passed.
- 253 combined regression tests passed.
- 40 measured benchmark requests completed.
- 100% controlled expected-answer matching.
- Approximately 1.89 GiB peak benchmark process memory.
- No additional software or API expenditure.

The results establish a functional local generation baseline
for subsequent RAG integration.

They do not establish production readiness or general
enterprise question-answering accuracy.

## 23. Next Milestone

Step 25 — Retrieval-Augmented Generation Integration.

The next milestone will connect the existing retrieval and
reranking pipeline to the local language model.

Planned capabilities include:

- Retrieval-to-generation orchestration.
- Context construction.
- Evidence deduplication.
- Token-budget-aware context selection.
- Grounded answer generation.
- Insufficient-evidence handling.
- Structured response metadata.
- End-to-end integration testing.

Citation validation, formal retrieval evaluation, factuality
assessment, latency optimisation and deployment will follow
in subsequent milestones.

---

End of Local LLM Integration Technical Report.
