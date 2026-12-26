"""Targeted CPU checks for the manually reviewed V2 RMSNorm candidate.

This executable benchmark is separate from generation. It expects the known
candidate's RMSNorm, pRMSNorm and RMSNormGRUCell interfaces, not arbitrary
paper-generated APIs. It does NOT provide a sandbox or universal verification.
Never pass an unreviewed candidate. No LLM calls are made by this runner.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from benchmarks.rmsnorm_regression import VALUES, P, EPS, partial_rms_reference


def evaluate(namespace, torch, *, extended=False):
    checks = []

    def check(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc),
                           "error_type": type(exc).__name__})

    def close(actual, expected, atol=1e-7, rtol=1e-6):
        if not torch.isfinite(actual).all().item():
            raise AssertionError("Nonfinite output")
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        return float((actual - expected).abs().max().item())

    def partial_paper():
        # Exact paper formula (eps=0); the engineering extension is tested
        # separately against the same formula with an explicit epsilon.
        x = torch.tensor([VALUES], dtype=torch.float64)
        errors = {}
        for eps in (0., EPS):
            k, expected = partial_rms_reference(VALUES, P, eps)
            model = namespace["pRMSNorm"](d=len(VALUES), p=P, eps=eps).double()
            if model.k != k:
                raise AssertionError(f"Expected ceiling k={k}, got {model.k}")
            errors[str(eps)] = close(model(x), torch.tensor([expected], dtype=x.dtype))
        return {"selected_elements": k, "max_absolute_errors": errors}

    def rms():
        rows = ((-3., 1., 2., 5.), (4., -2., 0., 1.))
        model = namespace["RMSNorm"](d=4, eps=EPS).double()
        expected = [[v / math.sqrt(sum(a*a for a in row)/len(row) + EPS)
                     for v in row] for row in rows]
        x = torch.tensor(rows, dtype=torch.float64)
        return {"max_absolute_error": close(model(x), torch.tensor(expected, dtype=x.dtype))}

    def partial_one():
        x = torch.tensor([[-2., 3., 0., 1.]], dtype=torch.float64)
        a = namespace["RMSNorm"](d=4, eps=EPS).double()
        b = namespace["pRMSNorm"](d=4, p=1., eps=EPS).double()
        return {"max_absolute_error": close(b(x), a(x))}

    def gradients():
        x = torch.tensor([[.3, -.6, 1.2, 2.]], dtype=torch.float64, requires_grad=True)
        for model in (namespace["RMSNorm"](d=4, eps=EPS),
                      namespace["pRMSNorm"](d=4, p=.5, eps=EPS)):
            if not torch.autograd.gradcheck(model.double(), (x,)):
                raise AssertionError("Input gradient check failed")
        return "Finite-difference input gradient checks passed for both modules"

    def stabilized_zero():
        x = torch.zeros(2, 4)
        for model in (namespace["RMSNorm"](d=4, eps=EPS),
                      namespace["pRMSNorm"](d=4, p=.5, eps=EPS)):
            close(model(x), x)
        return "Both outputs finite and zero with explicit positive epsilon"

    def gru(use_default):
        x = torch.tensor([[1., -1., 2., -.5, .2, .7, -2., 3.]]).repeat(2, 1)
        h = torch.zeros(2, 16)
        torch.manual_seed(123)
        kwargs = {} if use_default else {"eps": EPS}
        model = namespace["RMSNormGRUCell"](8, 16, **kwargs)
        output = model(x, h)
        finite = bool(torch.isfinite(output).all().item())
        if output.shape != h.shape or not finite:
            raise AssertionError(f"Zero hidden-state step: shape={tuple(output.shape)}, finite={finite}")
        return {"finite": finite, "shape": list(output.shape)}

    check("prmsnorm_paper_reference", partial_paper)
    check("rmsnorm_scalar_reference", rms)
    check("prmsnorm_full_fraction", partial_one)
    check("normalization_input_gradients", gradients)
    check("normalization_zero_with_positive_epsilon", stabilized_zero)
    check("gru_default_epsilon_zero_hidden", lambda: gru(True))
    check("gru_positive_epsilon_zero_hidden", lambda: gru(False))
    if extended:
        def encoder():
            torch.manual_seed(123)
            model = namespace["OrderEmbeddingGRUEncoder"](vocab_size=32, embedding_dim=8, hidden_size=16)
            result = model(torch.tensor([[1, 2, 3], [4, 5, 0]]), lengths=torch.tensor([3, 2]))
            finite = bool(torch.isfinite(result).all().item())
            if result.shape != (2, 16) or not finite:
                raise AssertionError(f"Default encoder: shape={tuple(result.shape)}, finite={finite}")
            return {"finite": finite, "shape": list(result.shape)}

        def recurrent_gradients():
            torch.manual_seed(123)
            x = torch.randn(2, 8, requires_grad=True)
            h = torch.zeros(2, 16, requires_grad=True)
            model = namespace["RMSNormGRUCell"](8, 16)
            out = model(x, h)
            if not torch.isfinite(out).all().item():
                raise AssertionError("Default recurrent forward produced nonfinite output")
            out.square().sum().backward()
            params = (x, h, *model.parameters())
            if any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in params):
                raise AssertionError("Default recurrent backward produced missing/nonfinite gradients")
            return "Input, hidden-state and parameter gradients are finite"

        check("encoder_default_epsilon_variable_lengths", encoder)
        check("gru_default_epsilon_gradients", recurrent_gradients)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--trust-reviewed-candidate", action="store_true",
                        help="Explicitly permit execution with your local user permissions")
    parser.add_argument("--report", type=Path, help="New JSON file; never overwrites prior artifacts")
    parser.add_argument("--extended", action="store_true", help="Also check default sequence encoder and recurrent gradients")
    args = parser.parse_args()
    if not args.trust_reviewed_candidate:
        parser.error("Refusing to execute without --trust-reviewed-candidate; review candidate first")
    if args.report and args.report.exists():
        parser.error("Report already exists; choose a new path")
    # Avoid inheriting common API keys. This is NOT a security boundary:
    # reviewed code still has local file and network permissions.
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "AZURE_OPENAI_API_KEY",
                "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.pop(key, None)
    import torch

    candidate = args.candidate.resolve()
    source_bytes = candidate.read_bytes()
    candidate_sha = hashlib.sha256(source_bytes).hexdigest()
    # Compile and execute the same bytes whose digest was recorded; omit the
    # candidate's __main__ test harness. Never run this on unreviewed code.
    namespace = {"__name__": "__reviewed_candidate__", "__file__": str(candidate)}
    exec(compile(source_bytes, str(candidate), "exec"), namespace)
    checks = evaluate(namespace, torch, extended=args.extended)
    passed = sum(c["passed"] for c in checks)
    result = {"candidate": candidate.name, "candidate_sha256": candidate_sha,
              "torch_version": str(torch.__version__), "execution": "manual_trusted_local_not_isolated",
              "status": "targeted_checks_passed" if passed == len(checks) else "targeted_checks_failed",
              "passed": passed, "total": len(checks), "checks": checks,
              "profile": "extended" if args.extended else "core",
              "scope": "RMSNorm candidate-specific forward, input gradient and zero-state checks; not comprehensive mathematical verification"}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(encoded + "\n")
    print(encoded)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
