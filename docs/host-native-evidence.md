# Collecting host-native SENet evidence

The host-native generation checkpoint and the independent SE benchmark are separate.
The collection script checks both against the original candidate, revalidates
the source/review/blueprint contracts and checks the PDF digest. It does not execute
the generated candidate, modify the run or call any model.

From the repository root, using the existing local run:

```powershell
python -m scripts.package_host_case output/senet-host --paper output/senet-v1.pdf --candidate output/senet-host.py --report output/senet-host-se-core.json --destination output/senet-host-native-evidence.zip
```

Review the four files before publishing. The generated ZIP contains only the
candidate, original benchmark report, manifest and short README. It does not
include the paper, extracted source text or model transcripts. The hashes
detect inconsistency; they do not independently authenticate the reported run.

Once reviewed, extract it into `examples/senet-host-native/` in the repository.
The release packager includes the case and verifies the file hashes:

```powershell
python scripts/package_skill.py output/research-to-implementation-skill.zip --require-host-evidence
```

The release command refuses to build if the host-native evidence directory is
missing or any listed artifact digest does not match. Choose new output names
if a ZIP already exists. No test execution is required during packaging.
