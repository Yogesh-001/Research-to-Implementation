# V1 baseline and V2 milestone 1

> Historical milestone. See the [README](../README.md) for the current pipeline,
> independent validation and recovery behavior. The legacy runner has since been removed.

Observed on 26 December 2026 using the developer's Windows Python 3.12 environment, Gemini 3.8 Flash via an OpenAI-compatible endpoint, and PyTorch CPU for the manually reviewed reference test.

| Baseline observation | V2 action |
|---|---|
| Chroma embedding raised an AttributeError with tokenizers 1.0.1; tokenizers 0.23.3 restored the component test | Constrain tokenizers below 1 |
| Architect returned an empty class list on one invocation; retry returned classes (root cause not established) | Reject empty stage outputs; surface provider/dependency failure |
| Comment-only generated code and `print(2 + 2 == 5)` were treated as successful by the critic | Structural checks cannot declare mathematical success |
| Original runner used a local subprocess, not a security boundary | No automatic candidate execution; explicit trust required for legacy subprocess helper |
| RMSNorm and pRMSNorm candidate passed its own tensor-shape assertions but differed from a floor-rounding comparator | Preserve both paper and implementation-convention references |

## pRMSNorm comparator correction (27 December 2026)

The original evaluation mistakenly assumed floor rounding was required by the
paper. Section 5 of the [arXiv v1 paper](https://arxiv.org/html/1910.07467v1)
explicitly specifies ceiling; the [authors' PyTorch implementation](https://github.com/bzhangGo/rmsnorm/blob/master/rmsnorm_torch.py)
uses `int(d * p)` (floor for positive values). It also places epsilon outside
the square root, unlike our shared-epsilon rounding comparator.

The original observed result is retained: for a 19-dimensional vector, fraction
0.25 and fifth feature 100, V1 selected 5 versus the floor comparator's 4;
maximum absolute difference was 97.76433563232422 and torch.allclose was false.
The comparison held epsilon placement constant to isolate rounding. **It was
not evidence of failure to conform to the paper.** No mathematical improvement
over V1 is claimed on this case.

The later V2 candidate selected 5 and matched the independent ceiling formula
with explicit epsilon 1e-6, reporting maximum absolute error 0.0 on the same
input. Its generated GRU failed a finite-output test with default epsilon zero
and an all-zero initial hidden state; positive epsilon 1e-6 gave finite output.
These are the developer's manual local observations, not aggregate benchmarks.
See [targeted validation](v2-rmsnorm-validation.md) for scope and reproduction.

## Remaining work

- Extract equations with source pages, distinguish quoted requirements and assumptions, and improve document coverage (V2 milestone 1 still uses the first 10,000 text characters and up to three rendered pages).
- Independently construct tests from the paper rather than the generator's own blueprint. Include numerical agreement, edge cases, gradients where meaningful, and transparent test evidence.
- Use an isolated, resource-bounded, credential-free execution environment. A subprocess alone is insufficient. Only then reintroduce bounded repair and verification.
- Compare multiple public research papers against reference implementations and publish reproducible results; no claimed accuracy improvement yet.
- Package the existing research-to-implementation workflow for marketplace evaluation after core functionality is verified.
