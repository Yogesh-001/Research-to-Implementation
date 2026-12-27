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

Reference unit tests exist. No second-paper candidate has been generated or
tested yet. When it is generated, inspect the source, select only the relevant
RoPE interface, and run the named checks against it. Do not feed the oracle to
the generating model; preserve the generated candidate before any repair.
