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

## Streamlit follow-up (28 December 2026)

A new local generation using Gemini 3.6 Flash and page 3 as visual evidence
completed through the Streamlit interface after one specification revision.
The model-based review accepted eight grounded facts. Its SEBlock used two
bias-free 1×1 convolutions on pooled features, rather than the linear layers
in the original case. The same predeclared benchmark supports both
representations without changes to the checks or numerical tolerances.

| Candidate | Excitation layers | Targeted CPU checks |
| --- | --- | ---: |
| Original CLI candidate | Linear | 7/7 |
| Streamlit candidate | 1×1 Conv2d | 7/7 |

A second execution of the Streamlit benchmark produced the same seven passing
verdicts and candidate SHA-256 digest. This is repeat testing of one candidate,
not a third independently generated SE implementation. All reported forward
comparison errors were zero on these fixtures. The candidate uses integer
division for the bottleneck, so channel counts smaller than the reduction
ratio are not covered by these results.

The [follow-up summary](evidence/senet-streamlit-v2.json) records the developer's
local console output and the candidate hash. The exact Streamlit candidate
file and its raw run artifacts are local and have not been packaged or
independently authenticated. The original published evidence remains unchanged.

To replay the follow-up against the original reviewed local candidate:

```powershell
python -m benchmarks.validate_se output/407831d2f6864d8d8a7463c35d48b36f/implementation.py.txt --class-name SEBlock --channels-arg channels --ratio-arg reduction_ratio --w1 excitation.0 --w2 excitation.2 --trust-reviewed-candidate --report output/407831d2f6864d8d8a7463c35d48b36f/se-validation-replay.json
```

As in the first case, the generator does not execute the code. Independent
checks are run manually on a reviewed local candidate, not in an isolated
runtime. Neither result verifies the full SE-ResNet model or its training.
