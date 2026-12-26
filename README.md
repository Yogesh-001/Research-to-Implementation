# Research-to-Implementation

A research-paper-to-PyTorch candidate generation pipeline, originally created for the Microsoft Build AI Hackathon. V2 is being developed on the `research-to-implementation-v2` branch.

## What it does today

1. **PDF ingestion**: extract text from every PDF page and render up to the first three page images with PyMuPDF. Documents above the 160,000-character labelled-text budget stop explicitly instead of being silently truncated.
2. **Research analyst**: extract architectural specifications, equations, concrete implementation requirements, source quotes with PDF page numbers, and explicitly labelled assumptions.
3. **Specification reviewer**: deterministically check that each exact quote exists on the claimed page, then use a separate model call to review the interpretation and missing requirements. One re-extraction is allowed after a rejected source contract or substantive review. If both attempts fail, no code is generated.
4. **Software architect**: retrieve PyTorch reference patterns and map every source-grounded fact to implementation classes. The original reviewed facts are copied into the blueprint.
5. **Code engineer**: produce a candidate PyTorch implementation from that blueprint and research contract.
6. **Static critic**: check that the candidate contains required classes and compiles as Python, without running it.

**Status:** `generated_unverified` means a candidate passed structural checks, not that it reproduces the paper. `model_review_accepted` is an LLM-based source review, using the configured model, not independent mathematical proof. Matching source quotes and a declared blueprint mapping do not guarantee semantic correctness. Generated source is never imported or executed by the V2 pipeline. Automatic code repair remains paused pending independent tests and a real isolated execution backend. The legacy subprocess runner is not a security sandbox.

Each run creates a unique directory in `output/`. Successful generation saves `specs.json`, `spec-review.json`, `blueprint.json`, `implementation.py.txt` and `report.json`. Attempt-specific extraction/review files are retained, including rejected attempts. A blocked run has a report but no candidate. The report records input coverage, PDF hash, model, review and verification status. Source is saved as text deliberately.

## Installation

Use Python 3.12 (the V1 local baseline was tested on Windows 3.12).

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

For PowerShell, no activation is required. The tokenizer dependency is constrained below version 1 because the V1 ChromaDB default embedding function failed with tokenizers 1.0.1. PyTorch is not required to generate and statically check code; it will be needed for future numerical execution. Install a suitable CPU/GPU build separately if needed for trusted local development.

Copy `.env.example` to `.env` and configure an OpenAI or Azure OpenAI compatible provider. For an OpenAI-compatible endpoint, set `MODEL_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL` and `OPENAI_BASE_URL` as appropriate. Never commit secrets; `.env` and virtual environments are ignored. The input PDF text and images are sent to your configured model provider.

## Check the components and run tests

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
& ".\.venv\Scripts\python.exe" verify.py
```

The unit tests include a pRMSNorm regression fixture, source-anchor and review-coverage checks, structural checks and mocked-provider integration checks (the latter require project dependencies). The component smoke test uses the bundled blueprint PDF and may download Chroma's embedding model. A component pass is not independent model validation.

## Generate a candidate

```powershell
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

CLI exit code 0 means generation completed; inspect `report.json` for verification status. Use a real architecture paper for substantive testing; the bundled hackathon blueprint is a component smoke-test input, not an architecture paper.

## V2 development

See [baseline findings and remaining work](docs/v2-baseline.md). See [milestone 2 source review](docs/v2-source-review.md) for current behavior and limitations. Next steps are independent numerical verification in a genuinely isolated runtime, followed by measured repair and multi-paper evaluation.
