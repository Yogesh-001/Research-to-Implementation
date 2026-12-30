# SENet: host-native Codex run

Paper: [Squeeze-and-Excitation Networks (arXiv v1)](https://arxiv.org/abs/1709.01507v1).

The developer reports using Codex's own reasoning to implement the paper through
SKILL.md, without a separate model API key. The accepted generation checkpoint
contains 10 source-grounded facts, all accepted by the model review.
The exported code matches the checkpoint. The separate trusted-local CPU
benchmark passed 7/7 SE-core checks using PyTorch 2.11.0+cpu.

The raw benchmark report names the original local candidate (senet-host.py);
implementation.py.txt contains those exact bytes. The manifest records the
candidate and report hashes. Source review is not independent mathematical proof.
The benchmark covers the SE recalibration block (equations 2–4), not the full
classifier architectures, training convergence or ImageNet accuracy. The local
execution was manually trusted, not sandboxed. This is developer-provided
evidence checked for consistency, not independently authenticated execution.

No paper text or raw model responses are published with this example.
