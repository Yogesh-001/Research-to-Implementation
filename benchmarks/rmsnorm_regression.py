"""Independent pRMSNorm numerical references (standard library only).

Paper section 5: https://arxiv.org/html/1910.07467v1
Authors' PyTorch code: https://github.com/bzhangGo/rmsnorm/blob/master/rmsnorm_torch.py

The paper uses ceiling; the authors' code uses int(d*p), i.e. floor for
positive dimensions and ratios. The floor comparator here intentionally uses
the same inside-sqrt epsilon as the ceiling comparator to isolate rounding;
it is NOT a full emulation of the authors' implementation (which adds eps
outside the square root). EPS is an explicit engineering extension.
"""

import math

VALUES = (1., 1., 1., 1., 100., *([2.] * 14))
P = 0.25
EPS = 1e-6


def partial_rms_reference(values, p, eps=EPS, *, rounding="ceil"):
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    if rounding not in ("ceil", "floor"):
        raise ValueError("rounding must be ceil or floor")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    count = math.ceil if rounding == "ceil" else math.floor
    k = count(len(values) * p)
    if k < 1:
        raise ValueError("partial subset would be empty")
    factor = math.sqrt(sum(x * x for x in values[:k]) / k + eps)
    if factor == 0:
        raise ValueError("normalization undefined for zero RMS without epsilon")
    return k, tuple(x / factor for x in values)


def assert_matches(candidate_k, candidate_values, atol=1e-5, *, rounding="ceil", eps=EPS):
    k, expected = partial_rms_reference(VALUES, P, eps, rounding=rounding)
    actual = tuple(candidate_values)
    if candidate_k != k:
        raise AssertionError(f"Expected k={k}, got k={candidate_k}")
    if len(actual) != len(expected):
        raise AssertionError("Output length mismatch")
    if any(not math.isfinite(a) or abs(a - b) > atol for a, b in zip(actual, expected)):
        raise AssertionError("Numerical output differs from independent reference")
