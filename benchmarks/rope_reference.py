"""Scalar RoPE oracle, independent of PyTorch or any generated candidate.

Source: RoFormer, arXiv:2104.09864v1, section 3.2, equations 14-16.
The paper uses consecutive coordinate pairs and theta_i=10000**(-2*i/d)
for zero-based i. Positions are absolute; the relative inner-product identity
follows from orthogonality and composition of the 2D rotation matrices.
"""

import math


def rotate(values, position, *, base=10000.0):
    d = len(values)
    if d < 2 or d % 2:
        raise ValueError("RoPE reference requires a positive even dimension")
    if not math.isfinite(position) or not math.isfinite(base) or base <= 0:
        raise ValueError("Position and positive base must be finite")
    output = []
    for i in range(d // 2):
        angle = position * base ** (-2 * i / d)
        c, s = math.cos(angle), math.sin(angle)
        a, b = values[2*i:2*i+2]
        output.extend((a*c - b*s, a*s + b*c))
    return tuple(output)


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")
    return math.fsum(x*y for x, y in zip(a, b))


def relative_dot(q, k, m, n, *, base=10000.0):
    return dot(q, rotate(k, n - m, base=base))
