"""Pre-declared SE-core checks, arXiv:1709.01507v1, equations 2-4.

This benchmark is separate from the generator. Only the adapter (class name,
constructor argument names and two layer paths) is selected after generation.
It checks the standalone recalibration module, not full SENet or training.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ATOL = 1e-7
RTOL = 1e-7
CASES = ((2, 4, 2, 3, 2), (3, 8, 1, 5, 4), (1, 16, 3, 2, 16))


def scalar_reference(batch, w1, w2):
    """Independent scalar implementation: inputs are NCHW nested lists."""
    result = []
    for channels in batch:
        z = [sum(sum(row) for row in plane) /
             (len(plane) * len(plane[0])) for plane in channels]
        h = [max(0., sum(a*b for a, b in zip(row, z))) for row in w1]
        gates = [1. / (1. + math.exp(-sum(a*b for a, b in zip(row, h))))
                 for row in w2]
        result.append([[[v * g for v in row] for row in plane]
                       for plane, g in zip(channels, gates)])
    return result


def evaluate(namespace, torch, adapter):
    checks = []

    def check(name, fn):
        try:
            checks.append(dict(name=name, passed=True, detail=fn()))
        except Exception as exc:
            checks.append(dict(name=name, passed=False, detail=str(exc),
                               error_type=type(exc).__name__))

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64)

    def data(n, c, h, w):
        t = torch.arange(n*c*h*w, dtype=torch.float64)
        return (torch.sin(t * .71) + .4 * torch.cos(t * .23)).reshape(n,c,h,w)

    def matrices(c, r):
        k = c // r
        w1 = [[.3 * math.sin(.8 + i * 1.3 + j * .9)
               for j in range(c)] for i in range(k)]
        w2 = [[.5 * math.cos(.6 + i * .7 + j * 1.1)
               for j in range(k)] for i in range(c)]
        return w1, w2

    def module(c, r, w1, w2):
        cls = namespace[adapter.class_name]
        m = cls(**{adapter.channels_arg: c, adapter.ratio_arg: r}).double().eval()
        with torch.no_grad():
            for path, values in ((adapter.w1, w1), (adapter.w2, w2)):
                layer = m.get_submodule(path)
                expected = tensor(values)
                shape = tuple(layer.weight.shape)
                if shape == (*expected.shape, 1, 1):
                    expected = expected[:, :, None, None]
                if shape != tuple(expected.shape):
                    raise AssertionError(f"{path}: expected {tuple(expected.shape)} or 1x1 Conv2d equivalent; got {shape}")
                layer.weight.copy_(expected)
                if layer.bias is not None:
                    layer.bias.zero_()
        return m

    def apply(m, x):
        y = m(x)
        if y.shape != x.shape or y.dtype != x.dtype:
            raise AssertionError(f"Expected {x.shape}/{x.dtype}, got {y.shape}/{y.dtype}")
        if not torch.isfinite(y).all():
            raise AssertionError("Nonfinite output")
        return y

    def compare(y, ref, label):
        error = (y - ref).abs().max().item()
        if not torch.allclose(y, ref, atol=ATOL, rtol=RTOL):
            raise AssertionError(f"{label}: max absolute error {error:.9g}")
        return error

    def bottleneck():
        for _, c, _, _, r in CASES:
            a,b = matrices(c,r)
            module(c,r,a,b)
        return {"channel_ratio_pairs": [[c,r] for _,c,_,_,r in CASES]}

    def half_gate():
        x = data(2,4,2,3)
        m = module(4,2,[[0.]*4 for _ in range(2)],[[0.]*2 for _ in range(4)])
        return {"max_absolute_error": compare(apply(m,x), x*.5, "zero matrices")}

    def reference():
        worst = 0.
        for n,c,h,w,r in CASES:
            x = data(n,c,h,w)
            a,b = matrices(c,r)
            m = module(c,r,a,b)
            ref = tensor(scalar_reference(x.tolist(), a, b))
            worst = max(worst, compare(apply(m,x), ref, f"shape {(n,c,h,w)} r={r}"))
        return {"max_absolute_error": worst}

    def batch_independence():
        x = data(3,8,2,3)
        a,b = matrices(8,2)
        m = module(8,2,a,b)
        return {"max_absolute_error": compare(apply(m,x), torch.cat([apply(m,v.unsqueeze(0)) for v in x]), "batch independence")}

    def spatial_equivariance():
        x = data(2,4,2,3)
        a,b = matrices(4,2)
        m = module(4,2,a,b)
        perm = [4,0,5,2,1,3]
        def shuffle(t):
            return t.flatten(2)[:,:,perm].reshape_as(t)
        return {"max_absolute_error": compare(apply(m,shuffle(x)), shuffle(apply(m,x)), "spatial permutation")}

    def coupling():
        a = [[1.,0.,0.,0.],[0.,0.,0.,0.]]
        b = [[0.,0.],[1.,0.],[0.,0.],[0.,0.]]
        m = module(4,2,a,b)
        x = torch.ones(1,4,2,3,dtype=torch.float64)
        more = x.clone()
        more[:,0] = 3.
        y,z = apply(m,x), apply(m,more)
        expected = 1/(1+math.exp(-3.)) - 1/(1+math.exp(-1.))
        error = compare(z[:,1]-y[:,1], torch.full_like(y[:,1],expected), "channel 0 to channel 1")
        return {"expected_gate_change": expected, "max_absolute_error": error}

    def gradient():
        a = [[.2,.3,.4,.1],[.1,.4,.2,.3]]
        b = [[.3,-.2],[-.2,.1],[.2,.4],[.1,-.3]]
        m = module(4,2,a,b)
        x = (data(1,4,2,2).abs()+.5).requires_grad_()
        if not torch.autograd.gradcheck(lambda v: apply(m,v), (x,),
                                        eps=1e-6, atol=1e-5, rtol=1e-3):
            raise AssertionError("Input gradient mismatch")
        apply(m,x).sum().backward()
        for path in (adapter.w1,adapter.w2):
            g = m.get_submodule(path).weight.grad
            if g is None or not torch.isfinite(g).all() or not g.abs().sum().item():
                raise AssertionError(f"{path}: missing, nonfinite or zero weight gradient")
        return "Input finite differences agree; both weight matrices receive finite nonzero gradients"

    check("se_bottleneck_dimensions", bottleneck)
    check("se_zero_weights_half_gate", half_gate)
    check("se_scalar_reference_multiple_shapes", reference)
    check("se_batch_independence", batch_independence)
    check("se_spatial_permutation_equivariance", spatial_equivariance)
    check("se_cross_channel_coupling", coupling)
    check("se_input_and_weight_gradients", gradient)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    for flag in ("class-name","channels-arg","ratio-arg","w1","w2"):
        p.add_argument("--"+flag, required=True)
    p.add_argument("--trust-reviewed-candidate", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if not args.trust_reviewed_candidate:
        p.error("Manually review the entire candidate before local execution")
    if args.report.exists():
        p.error("Report exists; choose a new path")
    for key in ("OPENAI_API_KEY","GEMINI_API_KEY","AZURE_OPENAI_API_KEY",
                "GOOGLE_API_KEY","ANTHROPIC_API_KEY"):
        os.environ.pop(key, None)
    import torch
    source = args.candidate.read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    namespace = {"__name__":"__reviewed_candidate__", "__file__":str(args.candidate)}
    exec(compile(source,str(args.candidate),"exec"),namespace)
    checks = evaluate(namespace,torch,args)
    passed = sum(c["passed"] for c in checks)
    report = dict(candidate=args.candidate.name, candidate_sha256=sha,
                  torch_version=str(torch.__version__), execution="manual_trusted_local_not_isolated",
                  status="targeted_checks_passed" if passed == len(checks) else "targeted_checks_failed",
                  passed=passed,total=len(checks),checks=checks,profile="se-core",
                  adapter={k:getattr(args,k) for k in ("class_name","channels_arg","ratio_arg","w1","w2")},
                  scope="Seven predefined SE recalibration checks, arXiv:1709.01507v1 equations 2-4; not full architecture or training validation")
    encoded = json.dumps(report,indent=2,allow_nan=False)
    with args.report.open("x",encoding="utf-8") as f:
        f.write(encoded+"\n")
    print(encoded)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
