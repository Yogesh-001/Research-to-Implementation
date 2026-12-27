"""Copy the reviewed RMSNorm experiment into a small, hash-checked evidence bundle.

No API calls or candidate execution. Only explicitly selected artifacts are
copied. Review the bundle before publishing it.
"""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re


SUMMARY = Path(__file__).resolve().parents[1] / "docs/evidence/rmsnorm-v2-repair.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(data):
    value = json.loads(data.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normal_text(data):
    return data.decode("utf-8-sig").replace("\r\n", "\n")


def check_validation(report, expected, checks, phase, environment):
    require(report.get("candidate") == "implementation.py.txt", "Unexpected candidate name")
    require(report.get("candidate_sha256") == expected["candidate_sha256"], "Validation digest mismatch")
    require(report.get("profile") == expected["profile"], "Validation profile mismatch")
    require(report.get("torch_version") == environment["torch_version"], "PyTorch version mismatch")
    require(report.get("execution") == environment["execution"], "Execution mode mismatch")
    verdicts = report.get("checks", [])
    require(isinstance(verdicts, list), "Missing checks")
    require(all(isinstance(c, dict) and isinstance(c.get("name"), str)
                and type(c.get("passed")) is bool for c in verdicts), "Invalid check verdict")
    actual = {c["name"]: c["passed"] for c in verdicts}
    desired = {c["name"]: c[phase] for c in checks}
    require(len(actual) == len(verdicts) and actual == desired, "Benchmark verdicts differ from recorded case")
    require(report.get("passed") == expected["passed"] == sum(actual.values()), "Pass count mismatch")
    require(report.get("total") == expected["total"] == len(actual), "Total count mismatch")
    require(report.get("status") == ("targeted_checks_passed" if all(actual.values())
                                     else "targeted_checks_failed"), "Validation status mismatch")


def collect(run_dir, repair_name, expected):
    require(re.fullmatch(r"repair-[0-9]{2,4}", repair_name), "Invalid repair directory name")
    repair = run_dir / repair_name
    files = {
        "before/implementation.py.txt": (run_dir / "implementation.py.txt").read_bytes(),
        "before/extended-validation.json": (run_dir / "extended-validation.json").read_bytes(),
        "after/implementation.py.txt": (repair / "implementation.py.txt").read_bytes(),
        "after/extended-validation.json": (repair / "extended-validation.json").read_bytes(),
        "repair.diff": (repair / "repair.diff").read_bytes(),
        "repair-report.json": (repair / "repair-report.json").read_bytes(),
    }
    before = digest(files["before/implementation.py.txt"])
    after = digest(files["after/implementation.py.txt"])
    require(before == expected["original"]["candidate_sha256"], "Original candidate hash mismatch")
    require(after == expected["repaired"]["candidate_sha256"], "Repaired candidate hash mismatch")
    check_validation(read_json(files["before/extended-validation.json"]), expected["original"],
                     expected["checks"], "before", expected["environment"])
    check_validation(read_json(files["after/extended-validation.json"]), expected["repaired"],
                     expected["checks"], "after", expected["environment"])
    report = read_json(files["repair-report.json"])
    require(report.get("status") == "repaired_unverified", "Unexpected repair status")
    require(report.get("original_candidate_sha256") == before, "Repair original digest mismatch")
    require(report.get("repaired_candidate_sha256") == after, "Repair candidate digest mismatch")
    require(report.get("source_pdf_sha256") == expected["paper"]["pdf_sha256"], "Source paper digest mismatch")
    require(report.get("model") == expected["environment"]["model"], "Repair model mismatch")
    original_code = normal_text(files["before/implementation.py.txt"])
    repaired_code = normal_text(files["after/implementation.py.txt"])
    actual_diff = "".join(difflib.unified_diff(original_code.splitlines(keepends=True),
                                               repaired_code.splitlines(keepends=True),
                                               fromfile="original", tofile="proposed_repair"))
    require(normal_text(files["repair.diff"]) == actual_diff, "Saved diff does not match candidate files")
    manifest = {"case": "rmsnorm-v2-repair", "paper": expected["paper"],
                "environment": expected["environment"],
                "before": expected["original"], "after": expected["repaired"],
                "files_sha256": {name: digest(data) for name, data in files.items()},
                "scope": "Integrity-checked local artifacts, not independently authenticated execution or full paper reproduction."}
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["README.md"] = BUNDLE_README.encode()
    return files


BUNDLE_README = """# RMSNorm repair experiment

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
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--repair", default="repair-02")
    parser.add_argument("--dest", type=Path, default=Path("examples/rmsnorm-repair"))
    args = parser.parse_args()
    try:
        require(not args.dest.exists(), "Destination already exists; refusing to overwrite")
        expected = read_json(SUMMARY.read_bytes())
        files = collect(args.run_dir, args.repair, expected)
        args.dest.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            dest = args.dest / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Packaging stopped: {exc}\n")
    print(f"Created {len(files)} integrity-checked files in {args.dest}")
    print("Review the files before publishing. No source PDF, raw provider responses, or .env was copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
