# V1 baseline and V2 milestone 1

Observed on 26 December 2026 using the developer's Windows Python 3.12 environment, Gemini 3.8 Flash via an OpenAI-compatible endpoint, and PyTorch CPU for the manually reviewed reference test.

| Baseline observation | V2 action |
|---|---|
| Chroma embedding raised an AttributeError with tokenizers 1.0.1; tokenizers 0.23.3 restored the component test | Constrain tokenizers below 1 |
| Architect returned an empty class list on one invocation; retry returned classes (root cause not established) | Reject empty stage outputs; surface provider/dependency failure |
| Comment-only generated code and `print(2 + 2 == 5)` were treated as successful by the critic | Structural checks cannot declare mathematical success |
| Original runner used a local subprocess, not a security boundary | No automatic candidate execution; explicit trust required for legacy subprocess helper |
| RMSNorm and pRMSNorm candidate passed its own tensor-shape assertions but a numerical pRMSNorm check failed | Preserve a deterministic independent regression fixture |

## pRMSNorm defect

Paper: [Root Mean Square Layer Normalization (2019), arXiv v1](https://arxiv.org/abs/1910.07467v1).

The developer's independent test used a 19-dimensional vector, fraction 0.25, and a large fifth feature (100). The expected subset count was 4 (floor); the generated code used ceiling and selected 5. The reported maximum absolute output error was 97.76433563232422; the torch.allclose comparison was false. The test held the epsilon convention constant to isolate rounding rather than asserting complete reproduction of the paper. These are the results of one local regression case, not aggregate benchmark statistics.

`benchmarks/rmsnorm_regression.py` preserves a standard-library numerical reference and the input. The test suite reproduces the rounding defect independently with a synthetic ceil-based implementation; it does not re-run the original LLM candidate or demonstrate that V2 now generates mathematically correct pRMSNorm.

## Remaining work

- Extract equations with source pages, distinguish quoted requirements and assumptions, and improve document coverage (V2 milestone 1 still uses the first 10,000 text characters and up to three rendered pages).
- Independently construct tests from the paper rather than the generator's own blueprint. Include numerical agreement, edge cases, gradients where meaningful, and transparent test evidence.
- Use an isolated, resource-bounded, credential-free execution environment. A subprocess alone is insufficient. Only then reintroduce bounded repair and verification.
- Compare multiple public research papers against reference implementations and publish reproducible results; no claimed accuracy improvement yet.
- Package the existing research-to-implementation workflow for marketplace evaluation after core functionality is verified.
