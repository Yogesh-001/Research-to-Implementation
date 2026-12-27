# RoPE repair experiment

Paper: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v1).

The fixed independent CPU benchmark passed 3/7 before repair and 7/7 after.
The repair preserved float64 precision in the rotation, frequencies and cache.
A first proposal was rejected for extending an internal helper signature.
After reviewing the optional parameter addition, the saved proposal was
replayed with explicit approval and no additional model call.

The before/after files, validation reports and diff are preserved. The
manifest records their hashes and the source PDF digest. This is a targeted
comparison of the rotary embedding component, not verification of attention,
the full encoder, model training, or all devices and dtype transitions.

To repeat both checks, inspect the candidates, install PyTorch and run:

```powershell
python -m benchmarks.validate_rope examples/rope-repair/before/implementation.py.txt --trust-reviewed-candidate
python -m benchmarks.validate_rope examples/rope-repair/after/implementation.py.txt --trust-reviewed-candidate
```

The first command is expected to exit nonzero; the second passed seven checks
in the recorded CPU environment. Neither command needs an LLM API. The trust
flag permits local execution, not isolation.
