# RMSNorm repair experiment

Paper: [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467v1).

The original and repaired files are preserved byte-for-byte. The same extended
benchmark passed 6/9 before repair and 9/9 afterward. See the JSON reports
and diff for the actual checks and changes. The manifest records file hashes.
The results are from a manually reviewed local CPU run, not full verification
or a reproduction of the paper's training experiments.

To repeat the numerical checks from the repository root, install PyTorch in
your Python environment, inspect both candidate files, and run:

```powershell
python -m benchmarks.validate_rmsnorm examples/rmsnorm-repair/before/implementation.py.txt --trust-reviewed-candidate --extended
python -m benchmarks.validate_rmsnorm examples/rmsnorm-repair/after/implementation.py.txt --trust-reviewed-candidate --extended
```

The first command is expected to return exit code 1 (three check failures).
The second produced nine passes in the recorded environment. The explicit
trust flag is required because this is local execution, not a sandbox.
No LLM API request is needed to replay the checks.
