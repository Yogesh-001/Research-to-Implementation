# Squeeze-and-Excitation experiment

The standalone SE block passed all seven predeclared CPU checks on the first
generated candidate from the accepted Gemini 3.6 Flash run. No repair was
required. Earlier API and grounding failures are recorded in the case notes.

The benchmark uses explicit weights and zero biases and compares with a
scalar implementation of equations (2)-(4). It does not verify the generated
SE-ResNet block, arbitrary channel sizes, all dtypes or training results.

To replay, inspect the candidate, install PyTorch and run from the repository root:

```powershell
New-Item -ItemType Directory -Force output | Out-Null
python -m benchmarks.validate_se examples/senet/implementation.py.txt --class-name SEBlock --channels-arg channels --ratio-arg reduction --w1 fc.0 --w2 fc.2 --trust-reviewed-candidate --report output/senet-replay.json
```

Choose a fresh report filename on each replay. The trust flag permits local
execution with your permissions; this is not a sandbox. No API call is needed.
The manifest records local file digests, not independent authentication.
