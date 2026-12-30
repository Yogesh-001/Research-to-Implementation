# Research-to-Implementation

Turn an AI research paper into a source-grounded PyTorch implementation candidate,
with explicit review stages, checkpoints and evidence-driven repair.

[Published skill on Agensi](https://www.agensi.io/skills/research-to-implementation)
| [SKILL.md](SKILL.md)
| [Standalone workflow](docs/standalone.md)

Originally developed for the Microsoft Build AI Hackathon, this project now offers
two ways to use the same research-to-code workflow:

- **Host-native agent skill:** the coding agent performs the reasoning itself,
  using local Python tools for PDF ingestion, source contracts, retrieval and
  checkpoint management. No separate model API key is needed.
- **Standalone pipeline:** Python CLI and a local Streamlit UI use a configured
  OpenAI, Azure OpenAI or OpenAI-compatible endpoint.

## Quick start: agent skill

Use the [Agensi listing](https://www.agensi.io/skills/research-to-implementation)
with a compatible agent, or clone the repository and install the minimal
host-native dependency in a Python 3.10+ virtual environment (3.12 recommended):

```sh
git clone https://github.com/Yogesh-001/Research-to-Implementation.git
cd Research-to-Implementation
python -m pip install -r requirements-skill.txt
```

Open the repository in your coding agent, provide a research PDF and ask:

> Follow the workflow in SKILL.md to implement the main component of this paper
> in PyTorch. Preserve source-grounding and review stages. Do not execute the
> generated code.

The agent needs its own model access and the ability to run local Python.
The host-native workflow was tested with Codex; Claude Code, Cursor and other
compatible agents have not been tested directly.

See [workflow commands and schemas](references/workflow.md) and
[numerical validation and repair](references/validation.md).

## Workflow

1. Ingest the PDF and index exact source segments, optionally rendering selected pages.
2. Extract mathematical and architectural facts with source IDs; record assumptions.
3. Review each fact against the source in a separate reasoning pass.
4. Map reviewed facts to a PyTorch blueprint using optional reference patterns.
5. Generate a candidate and run structural checks without executing it.
6. Independently review and test a candidate if authorized; use failed checks to
   guide bounded repair proposals.

The workflow saves a checkpoint and its evidence at each stage. A rejected
specification stops generation; interrupted runs can resume from accepted stages.
The completed candidate is labelled `generated_unverified`. Source grounding,
model review and structural checks are not mathematical proof.

## Evaluation

Recorded local experiments use independent, component-specific CPU checks.

| Component | Initial | After repair | Evidence |
| --- | ---: | ---: | --- |
| RMSNorm | 6/9 | 9/9 | [Case study](docs/v2-rmsnorm-validation.md) |
| RoPE | 3/7 | 7/7 | [Case study](docs/v2-rope-benchmark.md) |
| Squeeze-and-Excitation | 7/7 | Not needed | [Case study](docs/v2-senet-benchmark.md) |
| Squeeze-and-Excitation (Codex host-native) | 7/7 | Not needed | [Case artifacts](examples/senet-host-native/) |

The first three runs used the standalone pipeline. The RMSNorm repair fixed
nonfinite recurrent outputs and gradients at zero hidden state; the RoPE repair
preserved float64 precision. The fourth run used the host-native workflow and
was manually reviewed before independent testing.

The [example bundles](examples/) include hash-checked candidate code, validation
reports and repair evidence. These results do not verify full-network training,
accuracy, all architectures, or arbitrary papers. A separate Streamlit run is
[documented here](docs/evidence/senet-streamlit-v2.json).

## Standalone CLI and Streamlit

Use the standalone workflow if you prefer a configured model API rather than
a coding agent. Install `requirements.txt`, copy `.env.example` to `.env`, and
configure your provider. Do not commit credentials or private papers.

```sh
python -m pip install -r requirements.txt
python main.py path/to/paper.pdf
python -m streamlit run app.py --server.address 127.0.0.1
```

See the [standalone guide](docs/standalone.md) for environment variables,
PDF page selection, resume commands, timeouts and retries, and repair replay.
The API-backed mode sends extracted source text and selected images to the
configured provider; it may download an embedding model for local ChromaDB
retrieval.

## Tests and packaging

From the repository root:

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s benchmarks/tests -v
```

The tests cover source contracts, checkpoint integrity, review gates, bounded
repairs and numerical references. Install the full standalone dependencies
to run the mocked API-backed integration tests. The separate PyTorch candidate
benchmarks require PyTorch and explicit trust in the manually reviewed candidate.

Build a distribution ZIP with SKILL.md at its root:

```sh
python scripts/package_skill.py research-to-implementation-skill.zip --require-host-evidence
```

The packager checks the example digests and includes only allowlisted files.
It excludes private source PDFs, credentials, raw provider outputs and local runs.
See [host-native evidence collection](docs/host-native-evidence.md).

**Execution boundary:** the generation and repair workflows never execute the
generated candidate. The bundled numerical validation scripts execute explicitly
trusted local code and are not sandboxes. Review and isolate any untrusted code
before execution.

## Repository layout

- `SKILL.md`, `references/`: agent instructions and contracts.
- `pipeline/`: shared PDF, grounding, validation and repair logic; standalone agents.
- `benchmarks/`, `examples/`: independent checks and integrity-checked case evidence.
- `tests/`: general pipeline tests.
- `scripts/`: evidence collection and skill packaging.
- `docs/`: standalone guide, case studies and [original prototype history](docs/v2-baseline.md).
