# Research-to-Implementation

A research-paper-to-PyTorch candidate generation pipeline, originally created for the Microsoft Build AI Hackathon. V2 is being developed on the `research-to-implementation-v2` branch.

## Validation case studies

The first V2 evaluation used the 2019 RMSNorm paper. A fixed CPU benchmark
passed 6/9 checks before repair and 9/9 afterward. The model corrected a zero-state
GRU numerical-stability issue by changing the recurrent epsilon defaults.
The other six checks continued to pass; the full unit suite passed 84/84
before the repair experiment.

[Case study and commands](docs/v2-rmsnorm-validation.md) |
[Result summary](docs/evidence/rmsnorm-v2-repair.json)

The second V2 evaluation used the rotary position embedding (RoPE) component
of RoFormer (2021). The same seven predefined CPU checks passed 3/7 before
and 7/7 after repair. The repair preserved float64 precision for frequencies,
cached rotations and input gradients. A rejected private-helper change was
reviewed and replayed with explicit approval, without another model request.

[RoPE case study and commands](docs/v2-rope-benchmark.md) |
[RoPE result summary](docs/evidence/rope-v2-repair.json)

The third evaluation used the Squeeze-and-Excitation (SE) block. Its benchmark
was defined before generation. The successful Gemini 3.6 Flash candidate passed
7/7 CPU checks without repair or paper-specific changes to the core pipeline.
Earlier API and source-grounding failures are documented in the case study.

[SE case study and commands](docs/v2-senet-benchmark.md) |
[SE result summary](docs/evidence/senet-v2.json)

All three experiments used manually reviewed candidates and independent targeted
benchmarks. They are not full paper reproductions or proof of correctness on
arbitrary papers.

## Pipeline

1. **PDF ingestion**: extract and index text from every PDF page using PyMuPDF. Text-only by default; optionally render up to three explicitly selected PDF pages. Documents above the 160,000-character labelled-text budget stop explicitly instead of being silently truncated.
2. **Research analyst**: extract architectural specifications, equations, concrete implementation requirements, locally assigned source segment IDs, and explicitly labelled assumptions.
3. **Specification reviewer**: resolve each selected source ID to the original PDF excerpt locally (without model-generated quotations), then use a separate model call to review the interpretation and missing requirements. One reviewer-format repair is allowed without repeating extraction. One re-extraction is allowed after a rejected source contract or substantive review. If the review gate is not accepted, no code is generated.
4. **Software architect**: retrieve PyTorch reference patterns and map every source-grounded fact to implementation classes. The original reviewed facts are copied into the blueprint.
5. **Code engineer**: produce a candidate PyTorch implementation from that blueprint and research contract.
6. **Static critic**: check that the candidate contains required classes and compiles as Python, without running it.

**Status:** `generated_unverified` means a candidate passed structural checks, not that it reproduces the paper. `model_review_accepted` is an LLM-based source review, using the configured model, not independent mathematical proof. Matching source quotes and a declared blueprint mapping do not guarantee semantic correctness. Generated source is never imported or executed by the V2 pipeline. Automatic code repair loops remain paused pending independent tests and a real isolated execution backend. A separate, manually requested evidence-driven repair proposes bounded edits without executing them. The legacy subprocess runner is not a security sandbox.

Each run creates a unique directory in `output/`. Each ingested run saves `source-index.json` with exact page-indexed excerpts. Successful generation saves `specs.json`, `spec-review.json`, `blueprint.json`, `implementation.py.txt` and `report.json`. Attempt-specific extraction/review files and raw reviewer response text are retained, including rejected attempts. A blocked run has a report but no candidate. The report records input coverage, PDF hash, model, review and verification status. Source is saved as text deliberately.

## Installation

Use Python 3.12 (the V1 local baseline was tested on Windows 3.12).

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

For PowerShell, no activation is required. The tokenizer dependency is constrained below version 1 because the V1 ChromaDB default embedding function failed with tokenizers 1.0.1. PyTorch is not required to generate and statically check code; it is needed for the separate manually opted-in numerical benchmark. Install a suitable CPU/GPU build separately if needed for trusted local development.

Copy `.env.example` to `.env` and configure an OpenAI or Azure OpenAI compatible provider. For an OpenAI-compatible endpoint, set `MODEL_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL` and `OPENAI_BASE_URL` as appropriate. Never commit secrets; `.env` and virtual environments are ignored. The input PDF text and any explicitly selected page images are sent to your configured model provider.

## Check the components and run tests

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
& ".\.venv\Scripts\python.exe" verify.py
```

The unit tests include a pRMSNorm regression fixture, source-anchor and review-coverage checks, structural checks and mocked-provider integration checks (the latter require project dependencies). The component smoke test uses the bundled blueprint PDF and may download Chroma's embedding model. A component pass is not independent model validation.

## Generate a candidate

```powershell
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf
# Optional selective visual evidence:
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf --image-pages 3,7
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

If a run stops or is interrupted after a checkpoint has been written, resume from that run:

```powershell
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf --resume output/FAILED_RUN_ID
# Include the original --image-pages value if used.
```

Use the same configured model, source PDF and optional image page selection. Resume checks the source hash, exact source index, extraction contract and (for new runs) checkpoint file digests. It creates a new run directory, leaving the original unchanged. It can resume from:
 
- Locally validated extraction: rerun the source reviewer.
- Completed first review requesting revision: continue the remaining extraction attempt with its findings.
- Accepted review: revalidate the recorded review and proceed to architecture design.
- Completed blueprint: check its fact coverage and exact research contract, then proceed to code generation.

An interrupted run without a completed extraction requires a fresh run. A blocked specification cannot be resumed to bypass the review or two-extraction-attempt limit. Checkpoint hashes detect accidental edits, not malicious tampering by someone who can also edit the report. Only resume your own trusted run folders. Switching models requires a fresh run; there is no automatic model/provider fallback.

### API timeouts and retry policy

All agent and manual repair requests use the same transport settings. Configure in `.env` or your shell:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_REQUEST_TIMEOUT_SECONDS` | 180 | Per-operation HTTP I/O timeout, not a whole-run wall-clock deadline (10–600 seconds). |
| `LLM_TRANSIENT_RETRIES` | 1 | Extra attempts for temporary HTTP 500/502/503/504 or connection failures (0–2). |
| `LLM_RETRY_DELAY_SECONDS` | 5 | Base backoff in seconds (0–30); long or unsupported Retry-After values stop instead of waiting indefinitely. |

SDK automatic retries are disabled to avoid stacked retry loops. Each run report records the active transport policy. The terminal prints the stage, request attempt, elapsed time and retry outcome without logging keys, request bodies, headers or raw provider error messages. HTTP 429 and timeouts stop without automatic resend; check quota or service health before using `--resume`. HTTP I/O timeouts do not bound document parsing, retrieval downloads, or total runtime. A Ctrl+C interruption records the failed stage and preserves completed checkpoints where possible.

CLI exit code 0 means generation completed; inspect `report.json` for verification status. Use a real architecture paper for substantive testing; the bundled hackathon blueprint is a component smoke-test input, not an architecture paper.

## Replay the RMSNorm case (reviewed code only)

See [the validation notes](docs/v2-rmsnorm-validation.md) for the paper-versus-author rounding distinction, confirmed zero-state GRU failure, commands, and limitations. The targeted benchmark requires PyTorch and explicit trust in a manually reviewed candidate; it does not execute arbitrary generated code automatically or provide isolation.

To package the exact original and repaired files from the recorded local run:

```powershell
python -m benchmarks.package_rmsnorm_case output/RUN_ID --repair repair-02
```

The script verifies both candidate hashes, the before/after reports and the
diff, then copies only the selected evidence into `examples/rmsnorm-repair`.
Review those files before committing them. No candidate is executed and
no model call is made.

## Replay the RoPE case (reviewed code only)

Package the original and repaired candidates and recorded validation reports
from the local experiment. The original source PDF is required to verify the
digest but is not added to the bundle:

```powershell
python -m benchmarks.package_rope_case output/RUN_ID --paper output/roformer-v1.pdf --repair repair-02
```

The output is `examples/rope-repair`. Review all files before publishing.
The package checks the saved repair provenance, source digest, candidate
hashes, diff and benchmark verdicts without calling the provider or executing
candidate code.

## Replay the SE case (reviewed code only)

To package the original candidate and validation report from the recorded run:

```powershell
python -m benchmarks.package_se_case output/RUN_ID --paper output/senet-v1.pdf
```

The package checks the source and candidate digests, generation metadata and
all seven recorded numerical results before creating `examples/senet`.
See the [case study](docs/v2-senet-benchmark.md) for scope and replay instructions.

## Manual evidence-driven repair

With a saved failed targeted validation report, run `python -m pipeline.repair_candidate output/RUN_ID --validation-report output/RUN_ID/targeted-validation.json`. It checks the original digest and saved test verdicts, makes one logical model request (subject to the bounded transport retry policy) for bounded exact edits, and saves a new unverified candidate with a diff and assumptions. A previously rejected proposal can be reviewed and replayed offline with explicit approval for a named private helper's optional parameter extension; see [RoPE validation notes](docs/v2-rope-benchmark.md). The repaired candidate is never executed by the repair command; review it before manual retesting.

## V2 development

See [baseline findings and remaining work](docs/v2-baseline.md). See [milestone 2 source review](docs/v2-source-review.md) and [source-anchor follow-up](docs/v2-source-anchors.md). See [review recovery](docs/v2-review-recovery.md) for the recovery behavior. The second evaluation targets [RoPE](docs/v2-rope-benchmark.md). Automatic candidate execution still requires a genuinely isolated runtime.



