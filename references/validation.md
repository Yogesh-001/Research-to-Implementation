# Numerical checks and repair

Source anchors establish provenance, not mathematical correctness. The host workflow never executes a candidate. For a new research paper, derive an independent scalar or analytical reference from the source, define tolerances, shapes, invariants and gradients where applicable, then inspect code and get explicit approval before running. Prefer an isolated disposable environment with no credentials or network; do not present local Python as a sandbox. If execution is not authorized or possible, return the unverified candidate and test plan.

The bundled scripts cover specific interfaces from previous standalone runs, not arbitrary papers. They require PyTorch installed separately and explicit trust after reviewing the entire candidate. Choose a new report path. See `python -m benchmarks.validate_rmsnorm --help`, `python -m benchmarks.validate_rope --help` and `python -m benchmarks.validate_se --help`. The archived examples show RMSNorm 6/9 to 9/9, RoPE 3/7 to 7/7 and SENet 7/7, all targeted checks from earlier standalone runs; these are not host-native results. Do not run or reproduce them by default.

For a failed independent check, a repair proposal is a JSON object:
```json
{"edits":[{"old":"exact unique original text","new":"replacement text","reason":"Specific failure and rationale"}],"engineering_assumptions":[]}
```
Use `python -m pipeline.host_workflow repair --run RUN --input repair-proposal.json --validation-report REPORT.json`. The report must identify the exact candidate filename and SHA-256, include execution mode manual_trusted_local_not_isolated, status targeted_checks_failed, passed/total counts and named checks with Boolean passed and detail. These fields match the existing benchmark report format. A report from another candidate is rejected. For independent tests in a different execution environment, preserve the actual execution mode; this repair gate does not yet consume such reports. Never fabricate a report to trigger repair.

Keep edits bounded and preserve interfaces; optional private helper extensions require explicit user approval via `--allow-private-helper-extension Class._method`. Review the resulting diff; do not run the repaired code until approved. Re-run the same independent checks without changing tolerances. The latest repair stays `repaired_unverified`; a targeted passing report remains separate. Stop after two saved repair attempts.
