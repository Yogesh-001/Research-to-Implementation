# Targeted RMSNorm validation (27 December 2026)

The developer ran the original arXiv v1 paper with Gemini Helium via the
OpenAI-compatible endpoint, recovering a previously reviewed extraction.
The revised specification contained 25 grounded facts and its model review
was accepted. The pipeline generated a candidate with static status
`generated_unverified`. That status remains unchanged.

## Manual local evidence

| Check | Observed outcome |
| --- | --- |
| pRMSNorm, d=19, p=.25, eps=1e-6, same input as V1 | Selected 5; ceiling reference match true; maximum absolute error 0.0 |
| GRU, zero initial hidden state, generated default eps=0 | Nonfinite output |
| Same zero-state test with explicit eps=1e-6 | Finite output |

The paper specifies ceiling (arXiv v1 Section 5); the authors' PyTorch
reference uses floor via int(d*p). The original floor comparator is not a
paper-fidelity oracle. See [baseline correction](v2-baseline.md). The original
V1 candidate also selected 5; no before/after accuracy gain is established.

The GRU finding is a real runtime robustness defect: its bias-free hidden-state
projection of zeros is zero, and normalizing with epsilon zero yields division
by zero. Pure mathematical RMSNorm without epsilon has a restricted domain;
using zero epsilon as the default inside a zero-initialized recurrent module
is an inconsistent engineering choice. Explicit positive epsilon is not a
paper-stated requirement and must be recorded as a stability assumption.

The full seven-check benchmark was subsequently run on the developer's Windows
CPU environment (PyTorch 2.16.0+cpu): **6/7 passed**, with only
`gru_default_epsilon_zero_hidden` failing. The original candidate digest was
`4358fc6f773a8686a6633979f4a67fd0d9c5dcdb7ac933afe247461e99dc3bda`.
The scalar references and full-fraction comparison reported zero error, and
finite-difference input gradient checks passed. These are limited targeted
checks, not proof of full reproduction.

## Observed repair result

A like-for-like run of the same extended benchmark produced **6/9 passing
before and 9/9 passing after repair** (three previously failing checks fixed,
zero observed regressions among the other six). The first repair request
returned HTTP 503 and produced no candidate. A second explicit attempt produced
a bounded patch with Gemini Helium.

| Extended check | Original | Repaired |
| --- | --- | --- |
| Paper pRMSNorm reference (with and without explicit epsilon) | Pass, max error 0 | Pass, max error 0 |
| RMSNorm scalar reference | Pass, max error 0 | Pass, max error 0 |
| pRMSNorm full-fraction agreement | Pass, max error 0 | Pass, max error 0 |
| Normalization finite-difference input gradients | Pass | Pass |
| Zero inputs with positive epsilon | Pass | Pass |
| GRU default zero hidden state | Fail: nonfinite | Pass: finite |
| GRU explicit positive epsilon | Pass | Pass |
| Default variable-length encoder | Fail: nonfinite | Pass: finite |
| Default recurrent input/state/parameter gradients | Fail: nonfinite forward | Pass: finite gradients |

The proposed patch changed the default epsilon of RMSNormGRUCell and
OrderEmbeddingGRUEncoder from 0 to 1e-6, documented the engineering
assumption (not a paper claim), and strengthened the generated GRU smoke
checks. The standalone normalization formulas and exact-paper epsilon mode
were preserved. The developer reviewed the patch, confirmed the repaired
candidate SHA-256, and opted into local execution. The repaired candidate
digest is `68466d775a3d43d4c0226a3448796eb232c6792bc0048501d51773a8081cf12a`.
The full project unit suite also passed 84/84 before the experiment.

See the [machine-readable result summary](evidence/rmsnorm-v2-repair.json).
This summary is transcribed from the developer's local reports; it does not
include the raw candidate bytes or independently authenticate their execution.
Reproduction requires the exact saved local files or a fresh (potentially
different) generation. This is one observed candidate-level improvement from
66.7% to 100% benchmark pass rate, not an estimate of model accuracy or a
guarantee of generalization. No isolated execution, training reproduction,
or verification beyond the named checks is claimed.

## Package the exact run

From the repository root, use the original run directory and the successful
repair attempt:

```powershell
python -m benchmarks.package_rmsnorm_case output/RUN_ID --repair repair-02
```

This checks the known candidate hashes, benchmark verdicts and repair diff
before copying the selected case files. It omits the PDF, full source index,
raw provider responses, environment files and local run metadata. Review the
resulting `examples/rmsnorm-repair` directory before committing it.

## Reproduce and extend (reviewed code only)

Install PyTorch separately. Keep the original candidate and report unchanged.
Inspect every candidate before manually opting in to test execution.

```powershell
& ".\.venv\Scripts\python.exe" -m benchmarks.validate_rmsnorm output/RUN_ID/implementation.py.txt --trust-reviewed-candidate --report output/RUN_ID/targeted-validation.json
```

The targeted runner expects the reviewed candidate's class names and signatures.
It checks scalar forward references, ceiling rounding with and without epsilon,
full-fraction agreement, numerical input gradients, stabilized zero inputs and
the default versus stabilized GRU. It records the candidate digest and individual
test outcomes, with nonzero exit status for failures. It never updates the
original generation report or claims full mathematical verification. The runner
has local permissions; stripping common API keys is NOT sandboxing, and it
must never execute unreviewed code. No model requests are made by the runner.

## Evidence-driven repair (manual opt-in)

The extended benchmark adds two checks for affected callers: default variable-
length encoder output and finite recurrent gradients. Collect this on the
original reviewed candidate before repair for a like-for-like baseline:

```powershell
& ".\.venv\Scripts\python.exe" -m benchmarks.validate_rmsnorm output/RUN_ID/implementation.py.txt --trust-reviewed-candidate --extended --report output/RUN_ID/extended-validation.json
& ".\.venv\Scripts\python.exe" -m pipeline.repair_candidate output/RUN_ID --validation-report output/RUN_ID/extended-validation.json
```

The repair reads the saved validation verdicts, checks the candidate digest and
counts, and requires a generation report with accepted source/model review.
It requests a small exact-text patch from the configured model, including the
approved mathematical facts and assumptions. It rejects missing, ambiguous,
overlapping, excessive, invalid, or interface-changing edits. One model
request is attempted (SDK retries disabled); a failed attempt is recorded
rather than silently retried. The output is written to a new `repair-01`
directory and remains `repaired_unverified`. Review the diff AND source
before any execution. The original artifacts and benchmark remain unchanged.
The report records engineering assumptions separately from paper claims.
The digest ties evidence to bytes, not to an authenticated test execution.

After reviewing the repaired source:

```powershell
& ".\.venv\Scripts\python.exe" -m benchmarks.validate_rmsnorm output/RUN_ID/repair-01/implementation.py.txt --trust-reviewed-candidate --extended --report output/RUN_ID/repair-01/extended-validation.json
```

Compare the same named checks before and after repair; report any regressions.
These are manually initiated targeted experiments, not a guarantee of correctness
or automated execution. Automatic repair loops and untrusted-code execution
remain disabled pending a genuinely isolated backend.
