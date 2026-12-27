# Second case study: rotary position embedding

Paper: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v1),
arXiv v1 (2021). The target is RoPE, not a full RoFormer training reproduction.
Section 3.2, equations 14–16, define rotations of consecutive coordinate pairs
with frequencies `10000**(-2*i/d)` for zero-based pair index `i` and even
dimension `d`. Equation 15 is on PDF page 4 (one-based).

The numerical oracle in `benchmarks/rope_reference.py` is independent of the
candidate and uses standard-library scalar arithmetic. The choices below are
defined before generating a candidate:

| Check | Expected behavior |
| --- | --- |
| Position zero | Input unchanged |
| Nonzero position, dimension 4 | Match scalar pair rotations; frequencies 1 and 0.01 |
| Multiple vectors, positions and dimensions | Match the reference, preserve output shape |
| Norm preservation | Squared norm unchanged for every tested vector |
| Relative inner product | dot(R_m q, R_n k) equals dot(q, R_(n-m) k) |
| Shared position shift | Shifting both positions by the same amount preserves their inner product |
| Gradient | Double-precision input numerical gradient agrees with autograd |

Use positions 0, 1, 2, 7, 19, 31 and 1023/2048 where the candidate permits the
tested range. Use even dimensions 2, 4, 6 and 8, deterministic nonzero vectors,
and asymmetric query/key vectors so sign and coordinate-order mistakes are
observable. Use float64 for the primary numeric checks with absolute/relative
tolerance 1e-7 where appropriate; document any dtype limitation rather than
silently relaxing tolerances.

A thin adapter may map the candidate's public interface to the paper's
coordinate-pair representation (for example a documented equivalent
split-half representation). The adapter must not compute rotary values or
correct a wrong sign, frequency or position on behalf of the candidate.
Record unsupported interfaces and deviations rather than changing the oracle.
Do not assume individually signed attention scores must decay monotonically;
that is not a consequence of the rotation identity.

## Status

A resumed generation with the selected visual page produced a candidate with
23 reviewed source-grounded facts. Its `RotaryPositionEmbedding` class exposes
`dim`, `base`, `max_seq_len` and `position_ids`; the benchmark adapter uses
that interface directly and does not transform the returned rotations.
The initial candidate cast calculations to float32 even for float64 inputs.

After manually reviewing the candidate, run from the repository root:

```powershell
python -m benchmarks.validate_rope output/RUN_ID/implementation.py.txt --trust-reviewed-candidate --report output/RUN_ID/rope-validation.json
```

The seven checks above remain unchanged. The forward comparison uses float64
with atol=rtol=1e-7; finite-difference gradcheck uses eps=1e-6, atol=1e-5 and
rtol=1e-3 to account for numerical perturbation error. The multi-reference
check exercises both explicit positions and the default cache path. The
report is tied to the candidate hash. No model calls are needed. This is
local execution, not a sandbox; do not execute unreviewed output. The
attention layers, full encoder and training are outside this benchmark.

## Replaying a reviewed repair

The initial candidate passed 3 of 7 checks. Explicit-position reference,
relative inner product, common shift and double-precision gradient checks
failed. The first repair proposal addressed float64 frequency, cache and
rotation precision, but was rejected by the method signature guard because
it added an optional parameter to the internal cache builder.

The default guard remains strict. A human reviewing a saved failed proposal
can explicitly approve a named single-underscore helper to receive new
optional trailing positional or keyword-only parameters. Existing parameter
names/order, constructors, public methods and special methods stay protected.
The exception does not permit required-parameter additions or removals.
For example, after reviewing the saved proposal and its callers:

```powershell
python -m pipeline.repair_candidate output/RUN_ID --validation-report output/RUN_ID/rope-validation.json --reuse-attempt repair-01 --attempt-name repair-02 --allow-private-helper-extension RotaryPositionEmbedding._build_cache
```

This replays the saved model response without a provider request, verifies the
original candidate/source and validation evidence against the previous
attempt, applies the same bounded exact-text edits, and records the explicit
approval and proposal digest in a new report. The previous failed attempt is
preserved. The output is still an unverified candidate: review its diff
before executing the unchanged independent benchmark. This does not prove
compatibility across every dtype transition, device, attention layer, or
training configuration.

## Recorded result

The same seven checks, on PyTorch 2.16.0+cpu, passed 3/7 before repair and
7/7 afterward. All four previously failing checks passed, and all three
previously passing checks continued to pass. The repaired multi-reference
comparison recorded a maximum absolute error of approximately 2.89e-14
across the tested dimensions and positions. The finite-difference gradient
check also passed.

[Result summary and candidate hashes](evidence/rope-v2-repair.json).

To preserve the exact reviewed local evidence:

```powershell
python -m benchmarks.package_rope_case output/RUN_ID --paper output/roformer-v1.pdf --repair repair-02
```

Review the resulting `examples/rope-repair` directory before committing it.
The package contains the original/repaired code, validation reports, repair
diff and reports, and a hash manifest; it excludes the source PDF and raw
provider responses. These results are reported from the local trusted CPU
execution, not independent authentication or full RoFormer reproduction.

