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

Next: use the saved failures to drive a bounded repair with explicit engineering
assumptions, test the revised candidate against the same fixtures, and evaluate
additional papers. Automatic execution/repair remains disabled pending an
isolated execution backend.
