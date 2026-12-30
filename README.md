# Research-to-Implementation

Generate PyTorch implementation candidates from AI research papers using
source-grounded specifications, retrieval-assisted architecture design and
LLM-based code generation. The pipeline was originally built for the Microsoft
Build AI Hackathon.

## Host-native skill (Claude Code, Codex and compatible agents)

The standalone API-backed workflow remains available. For a host that reads
`SKILL.md` and can run local Python, the host itself performs extraction,
review, architecture and code generation. No separate model API key is
required. The skill reuses the source contracts, PDF tools and bounded repair
checks; retrieval uses a small offline lexical index instead of ChromaDB.

Install `requirements-skill.txt` in a Python environment, then ask the host to
use [SKILL.md](SKILL.md) to implement a research PDF. See
[workflow](references/workflow.md) for the checkpoint commands and
[validation](references/validation.md) for independent benchmark guidance.
The host needs its own model access. Host-native generation does not execute
the candidate. A separate Codex host-native SENet run was reviewed locally
and passed the same seven predefined SE-core checks. The
[host-native evidence](examples/senet-host-native/) includes the original
candidate, benchmark report and integrity manifest. Claude Code and Cursor
have not been tested directly.

Build a distribution ZIP (SKILL.md at root). Use
`--require-host-evidence` for a release that must include the collected
host-native SENet case. The packager verifies example file digests before
including them. See [host-native evidence collection](docs/host-native-evidence.md)
for the release workflow.

Build the submission package:
```sh
python scripts/package_skill.py research-to-implementation-skill.zip --require-host-evidence
```

## How it works

1. **PDF ingestion:** extract text from every page and index exact source segments.
   Optionally render up to three pages for diagrams and equations.
2. **Research analyst:** extract equations, architectural requirements and
   assumptions, with source IDs for each research fact.
3. **Specification reviewer:** resolve source IDs locally and review each fact
   against the paper in a separate model call. Allow one format correction and
   one specification revision; stop if the source review fails.
4. **Software architect:** retrieve PyTorch engineering patterns from ChromaDB
   and map every reviewed fact to implementation classes.
5. **Code engineer:** generate PyTorch code from the reviewed contract.
6. **Validation critic:** compile and inspect the code without executing it.

A completed run is labelled `generated_unverified`. The source review uses
the configured model, not independent mathematical proof. A valid source
anchor or successful Python compilation does not establish implementation
correctness.

Each run saves its source index, specification, review, blueprint, candidate
and report under a unique directory in `output/`. Rejected attempts and
review responses are retained. A blocked specification produces no candidate.
The input budget is 160,000 labelled text characters; larger documents stop
rather than silently truncating the paper.

## Evaluation

Three research papers were processed through the standalone generation pipeline.
SENet was also processed through the host-native skill. Independent CPU
benchmarks were defined for selected components:

| Component | Initial checks | After repair | Evidence |
| --- | ---: | ---: | --- |
| RMSNorm (2019) | 6/9 | 9/9 | [Case study](docs/v2-rmsnorm-validation.md) · [Artifacts](examples/rmsnorm-repair/) |
| RoPE (2021) | 3/7 | 7/7 | [Case study](docs/v2-rope-benchmark.md) · [Artifacts](examples/rope-repair/) |
| Squeeze-and-Excitation (2017) | 7/7 | Not required | [Case study](docs/v2-senet-benchmark.md) · [Artifacts](examples/senet/) |
| Squeeze-and-Excitation (Codex host-native) | 7/7 | Not required | [Artifacts](examples/senet-host-native/) |

The RMSNorm repair addressed nonfinite recurrent outputs and gradients from
zero hidden states. The RoPE repair preserved float64 precision. SENet passed
its targeted checks without repair. These are recorded local experiments
with manually reviewed candidates, not full model or training reproductions.
They do not establish correctness on arbitrary papers.

A separate generation through the local Streamlit interface produced a
1×1 convolution-based SE block rather than the earlier linear-layer version.
Both passed the same seven predefined checks; the second candidate also passed
a repeat run with the same SHA-256 hash. See the [follow-up result](docs/evidence/senet-streamlit-v2.json).
The follow-up is developer-reported; the original case bundles contain the
hash-checked candidate artifacts.

The case studies contain the numerical checks, reproduction commands, failure
analysis and limitations.

## Setup

Python 3.12 is recommended. From PowerShell:

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with your OpenAI or Azure OpenAI configuration. For an
OpenAI-compatible endpoint, set `MODEL_PROVIDER=openai`, `OPENAI_API_KEY`,
`OPENAI_MODEL` and optionally `OPENAI_BASE_URL`. Never commit API keys or
private PDFs. Extracted text and selected images are sent to your configured
provider. ChromaDB may download an embedding model on its first use;
`tokenizers<1` avoids the observed V1 embedding API incompatibility.

PyTorch is only required for the separate numerical benchmarks, not candidate
generation or structural validation. Install a suitable CPU or GPU build
before running reviewed benchmarks.

## Run

```powershell
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf
# Optional visual evidence:
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf --image-pages 3,7
```

For the local Streamlit interface:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
```

Upload a paper, select optional image pages and generate a candidate. The app
reads provider settings from the environment, displays the run log and lets you
download the unverified implementation and report. Restart it after changing
provider settings. It is intended for local, single-user use.

### Resume an interrupted run

```powershell
& ".\.venv\Scripts\python.exe" main.py path/to/research-paper.pdf --resume output/FAILED_RUN_ID
```

You can also enter the failed run directory in the local UI. Use the same PDF,
model and image-page selection. Resume creates a new run and checks the source
hash, exact source index, saved facts and artifact digests where available.
It can restart from a grounded extraction, pending specification revision,
accepted review or completed blueprint. It cannot bypass a rejected review or
extend the revision budget. Only resume your own trusted run directories.

### API reliability

Set these values in your shell or `.env` if needed:

| Variable | Default |
| --- | ---: |
| `LLM_REQUEST_TIMEOUT_SECONDS` | 180 |
| `LLM_TRANSIENT_RETRIES` | 1 |
| `LLM_RETRY_DELAY_SECONDS` | 5 |

The timeout is HTTP I/O, not a whole-run deadline. SDK retries are disabled.
Temporary HTTP 500/502/503/504 or connection failures may retry within the
configured budget; a timeout or HTTP 429 stops without resending. Resume
after checking provider availability or quota. Switching models requires
a fresh run. See [recovery notes](docs/v2-review-recovery.md).

## Tests

Run the general pipeline suite and the experiment-specific reference and
packaging tests separately:

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
& ".\.venv\Scripts\python.exe" -m unittest discover -s benchmarks/tests -v
& ".\.venv\Scripts\python.exe" verify.py
```

The suites cover source contracts, checkpoints, API failure handling, mocked
model calls, structural validation, bounded repairs and evidence integrity.
The component check uses a temporary synthetic PDF and does not request
model generation. These tests are separate from executing the generated
PyTorch candidates.

## Manual repair and benchmark replay

After independently testing a manually reviewed candidate, pass its failed
validation report to the repair command:

```powershell
python -m pipeline.repair_candidate output/RUN_ID --validation-report output/RUN_ID/targeted-validation.json
```

It checks the original candidate digest and recorded test verdicts, proposes
bounded edits, and saves an unverified candidate, diff and assumptions.
Review the changes before retesting. The [RoPE case study](docs/v2-rope-benchmark.md)
also explains how to replay a rejected repair proposal offline.

The [RMSNorm](docs/v2-rmsnorm-validation.md), [RoPE](docs/v2-rope-benchmark.md)
and [SENet](docs/v2-senet-benchmark.md) case studies include commands for
replaying benchmarks and packaging the exact recorded evidence.

**Execution boundary:** the pipeline and repair command never run generated
code. Numerical benchmark execution requires explicit trust after manual review
and is not isolated. Full automated validation requires a genuinely isolated
execution environment.

## Repository

- `pipeline/`: reusable generation, review, recovery and repair logic.
- `tests/`: pipeline tests.
- `benchmarks/`: paper-specific independent checks and evidence packaging.
- `examples/`: recorded experiment artifacts.
- `docs/`: case studies, development findings and archived original design.

See the [V1 baseline](docs/v2-baseline.md) and [source-anchor design](docs/v2-source-anchors.md)
for the main changes from the hackathon prototype.
