"""Replay the pre-defined RoPE benchmark against a manually reviewed candidate.

Adapter: RotaryPositionEmbedding(dim, base, max_seq_len) and
forward(x, position_ids). The adapter only constructs the module and passes
input tensors/positions; the scalar oracle supplies expected results.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from benchmarks.rope_reference import rotate, relative_dot


ATOL = 1e-7
RTOL = 1e-7
DIMS = (2, 4, 6, 8)
POSITIONS = (0, 1, 2, 7, 19, 31, 1023, 2048)


def vector(dim, row=0):
    return tuple((-1 if (j + row) % 2 else 1) * (.37 * (j+1) + .13 * row)
                 for j in range(dim))


def evaluate(namespace, torch):
    checks = []

    def check(name, fn):
        try:
            checks.append({"name": name, "passed": True, "detail": fn()})
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc),
                           "error_type": type(exc).__name__})

    def model(dim):
        return namespace["RotaryPositionEmbedding"](dim=dim, base=10000.0,
                                                    max_seq_len=8).double().eval()

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64)

    def apply(module, x, positions=None):
        pos = None if positions is None else torch.tensor(positions, dtype=torch.long)
        actual = module(x, position_ids=pos)
        if actual.shape != x.shape or actual.dtype != x.dtype:
            raise AssertionError(f"Output shape/dtype {tuple(actual.shape)}/{actual.dtype} "
                                 f"does not preserve input {tuple(x.shape)}/{x.dtype}")
        if not torch.isfinite(actual).all().item():
            raise AssertionError("Nonfinite rotation output")
        return actual

    def compare(actual, expected, label):
        if actual.shape != expected.shape or not torch.isfinite(actual).all().item():
            raise AssertionError(f"{label}: shape mismatch or nonfinite output")
        error = float((actual - expected).abs().max().item())
        if not torch.allclose(actual, expected, atol=ATOL, rtol=RTOL):
            raise AssertionError(f"{label}: maximum absolute error {error:.9g}, "
                                 f"tolerances atol={ATOL}, rtol={RTOL}")
        return error

    def position_zero():
        x = tensor([[vector(4)]])
        return {"max_absolute_error": compare(apply(model(4), x, [0]), x, "position zero")}

    def pair_frequency():
        x = tensor([[[1., 0., 1., 0.]]])
        expected = tensor([[rotate((1., 0., 1., 0.), 1)]])
        return {"max_absolute_error": compare(apply(model(4), x, [1]), expected,
                                              "dim=4, position=1")}

    def multi_reference():
        worst = 0.
        for dim in DIMS:
            module = model(dim)
            rows = [vector(dim, row % 3) for row in range(len(POSITIONS))]
            x = tensor([rows])
            expected = tensor([[rotate(v, p) for v, p in zip(rows, POSITIONS)]])
            worst = max(worst, compare(apply(module, x, list(POSITIONS)), expected,
                                       f"explicit positions {POSITIONS}, dim={dim}"))
            # Also exercise default sequential positions and dynamic cache growth.
            rows = [vector(dim, row % 3) for row in range(32)]
            x = tensor([rows])
            expected = tensor([[rotate(v, p) for p, v in enumerate(rows)]])
            worst = max(worst, compare(apply(module, x), expected,
                                       f"default positions 0..31, dim={dim}"))
        return {"dimensions": list(DIMS), "positions": list(POSITIONS), "max_absolute_error": worst}

    def norm_preservation():
        worst = 0.
        for dim in DIMS:
            x = tensor([[vector(dim, i % 3) for i in range(len(POSITIONS))]])
            y = apply(model(dim), x, list(POSITIONS))
            worst = max(worst, compare(y.square().sum(-1), x.square().sum(-1),
                                       f"squared norms dim={dim}"))
        return {"max_absolute_squared_norm_error": worst}

    def qrkr(module, dim, m, n):
        q, k = vector(dim), tuple(v + .19 * j for j, v in enumerate(vector(dim, 1)))
        a = apply(module, tensor([[q]]), [m])
        b = apply(module, tensor([[k]]), [n])
        return (a * b).sum(), q, k

    def relative_position():
        worst = 0.
        for dim in DIMS:
            module = model(dim)
            for m, n in ((0, 0), (2, 7), (19, 2), (1023, 2048)):
                actual, q, k = qrkr(module, dim, m, n)
                expected = tensor(relative_dot(q, k, m, n))
                worst = max(worst, compare(actual, expected, f"relative dot dim={dim}, m={m}, n={n}"))
        return {"max_absolute_dot_error": worst}

    def shared_shift():
        worst = 0.
        for dim in DIMS:
            module = model(dim)
            for m, n in ((2, 7), (19, 2), (1023, 2048)):
                a, _, _ = qrkr(module, dim, m, n)
                b, _, _ = qrkr(module, dim, m+31, n+31)
                worst = max(worst, compare(a, b, f"shared shift 31, dim={dim}, m={m}, n={n}"))
        return {"max_absolute_shift_error": worst}

    def gradient():
        module = model(4)
        x = tensor([[vector(4), vector(4, 1)]]).requires_grad_()
        def fn(value):
            return apply(module, value, [2, 7])
        # Standard finite-difference settings account for perturbation error;
        # they are distinct from the forward reference tolerance.
        if not torch.autograd.gradcheck(fn, (x,), eps=1e-6, atol=1e-5, rtol=1e-3):
            raise AssertionError("Double precision finite-difference gradient check failed")
        return "Input gradient agrees with finite differences"

    check("rope_position_zero", position_zero)
    check("rope_pair_rotation_and_frequency", pair_frequency)
    check("rope_multi_reference", multi_reference)
    check("rope_norm_preservation", norm_preservation)
    check("rope_relative_inner_product", relative_position)
    check("rope_shared_position_shift", shared_shift)
    check("rope_input_gradient", gradient)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--trust-reviewed-candidate", action="store_true",
                        help="Explicitly permit execution with local user permissions")
    parser.add_argument("--report", type=Path, help="New JSON report; never overwritten")
    args = parser.parse_args()
    if not args.trust_reviewed_candidate:
        parser.error("Review candidate first; explicit --trust-reviewed-candidate required")
    if args.report and args.report.exists():
        parser.error("Report already exists; choose a new path")
    # This removes common keys, not all sensitive data. Local execution is NOT
    # isolated. Do not execute unreviewed model output.
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "AZURE_OPENAI_API_KEY",
                "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.pop(key, None)
    import torch

    candidate = args.candidate.resolve()
    source = candidate.read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    namespace = {"__name__": "__reviewed_candidate__", "__file__": str(candidate)}
    exec(compile(source, str(candidate), "exec"), namespace)
    checks = evaluate(namespace, torch)
    passed = sum(c["passed"] for c in checks)
    report = {"candidate": candidate.name, "candidate_sha256": sha,
              "torch_version": str(torch.__version__),
              "execution": "manual_trusted_local_not_isolated",
              "status": "targeted_checks_passed" if passed == len(checks) else "targeted_checks_failed",
              "passed": passed, "total": len(checks), "checks": checks, "profile": "rope-core",
              "scope": "Seven pre-defined RoPE rotation checks, not full attention, encoder or training validation"}
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(encoded + "\n")
    print(encoded)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
