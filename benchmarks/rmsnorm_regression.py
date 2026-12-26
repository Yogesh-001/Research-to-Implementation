"""Independent pRMSNorm regression fixture; intentionally no LLM or PyTorch dependency.

Paper: https://arxiv.org/abs/1910.07467v1
Tests floor-based subset selection, using epsilon inside the square root to
match the V1 candidate's convention and isolate the rounding defect.
"""

import math

VALUES = (1., 1., 1., 1., 100., *([2.] * 14))
P = 0.25
EPS = 1e-6


def partial_rms_reference(values, p, eps=EPS):
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    k = math.floor(len(values) * p)
    if k < 1:
        raise ValueError("partial subset would be empty")
    factor = math.sqrt(sum(x * x for x in values[:k]) / k + eps)
    return k, tuple(x / factor for x in values)


def assert_matches(candidate_k, candidate_values, atol=1e-5):
    k, expected = partial_rms_reference(VALUES, P)
    actual = tuple(candidate_values)
    if candidate_k != k:
        raise AssertionError(f"Expected k={k}, got k={candidate_k}")
    if len(actual) != len(expected):
        raise AssertionError("Output length mismatch")
    if any(not math.isfinite(a) or abs(a - b) > atol for a, b in zip(actual, expected)):
        raise AssertionError("Numerical output differs from independent reference")
