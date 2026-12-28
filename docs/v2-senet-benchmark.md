# Third case study: Squeeze-and-Excitation

Paper: [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507v1).

This case tests a different neural computation from RMSNorm and RoPE. The
benchmark was committed before the experiment ([298c017](https://github.com/Yogesh-001/Research-to-Implementation/commit/298c01736396e0d4974a271e4e9dec7842e6c0fb)).
The core pipeline, agent prompts and retrieval patterns were unchanged for
the experiment. The target is the SE recalibration module, not the full model.

## Generation

The successful run used Gemini 3.6 Flash, indexed all 11 PDF pages and rendered
page 3, extracted six locally grounded facts and passed the model-based source
review. The first generated candidate passed structural screening and was
manually reviewed before execution. Earlier Helium review requests returned
HTTP 503; Flash-Lite twice produced a specification with an invalid architecture
fact reference and was blocked. The successful candidate needed no repair.

## CPU numerical checks

| Check | Result |
| --- | --- |
| Bottleneck dimensions | Pass |
| Zero weights produce half-scale gates | Pass |
| Scalar reference on multiple input shapes | Pass |
| Batch independence | Pass |
| Spatial permutation equivariance | Pass |
| Cross-channel coupling | Pass |
| Input finite differences and finite nonzero weight gradients | Pass |

All seven passed with PyTorch 2.16.0+cpu. The measured forward reference errors
were zero on the tested fixtures. Network weights are set explicitly and
biases zeroed by the benchmark for comparison with equations (2)-(4).
The finite-difference check covers input gradients; weight gradients are
checked for finiteness and nonzero magnitude, not finite-difference agreement.

This is targeted SE-core evidence; it does not validate the SE-ResNet wrapper,
arbitrary dimensions or precision modes, or reproduce training or accuracy
claims. Local execution was explicitly trusted, not isolated. The generation
report's status remains `generated_unverified`; the numerical report separately
records the targeted checks.

[Recorded result summary](evidence/senet-v2.json)

To package the original local artifacts without running the model or code:

```powershell
python -m benchmarks.package_se_case output/RUN_ID --paper output/senet-v1.pdf
```

Review the resulting `examples/senet` directory before publishing. It contains
only the candidate, test report, selected generation metadata, manifest and
replay instructions.
