"""Package the documented SE-core experiment without executing code or calling a model."""
import argparse
import json
from pathlib import Path

from benchmarks.package_rmsnorm_case import check_validation, digest, read_json, require

SUMMARY = Path(__file__).resolve().parents[1] / "docs/evidence/senet-v2.json"

BUNDLE_README = """# Squeeze-and-Excitation experiment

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
"""


def collect(run_dir, paper_path, expected):
    files = {
        "implementation.py.txt": (run_dir / "implementation.py.txt").read_bytes(),
        "se-validation.json": (run_dir / "se-validation.json").read_bytes(),
    }
    require(digest(files["implementation.py.txt"]) == expected["candidate"]["candidate_sha256"],
            "Candidate hash mismatch")
    paper_hash = digest(paper_path.read_bytes())
    require(paper_hash == expected["paper"]["pdf_sha256"], "Source PDF hash mismatch")
    generation = read_json((run_dir / "report.json").read_bytes())
    require(generation.get("source_sha256") == paper_hash, "Generation source digest mismatch")
    for field, value in expected["generation"].items():
        require(field in generation and generation[field] == value,
                f"Generation report mismatch: {field}")
    validation = read_json(files["se-validation.json"])
    check_validation(validation, expected["candidate"], expected["checks"], "initial", expected["environment"])
    require(validation.get("adapter") == expected["adapter"], "Benchmark adapter mismatch")
    recorded_details = {c["name"]: c.get("detail") for c in validation["checks"]}
    require(recorded_details == {c["name"]: c["detail"] for c in expected["checks"]},
            "Benchmark numerical details differ from recorded case")

    # Publish only explicitly selected generation metadata; no source excerpts,
    # raw provider responses, absolute run paths, credentials or source PDF.
    summary = {field: generation[field] for field in expected["generation"]}
    summary["source_sha256"] = paper_hash
    files["run-summary.json"] = (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    manifest = {
        "case": expected["case"],
        "paper": expected["paper"],
        "benchmark": expected["benchmark"],
        "environment": expected["environment"],
        "candidate": expected["candidate"],
        "files_sha256": {name: digest(data) for name, data in files.items()},
        "scope": "Local integrity-checked evidence, not independent authentication or full paper reproduction."
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    files["README.md"] = BUNDLE_README.encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=Path("examples/senet"))
    args = parser.parse_args()
    try:
        require(not args.dest.exists(), "Destination already exists; refusing to overwrite")
        files = collect(args.run_dir, args.paper, read_json(SUMMARY.read_bytes()))
        args.dest.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            (args.dest / name).write_bytes(data)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Packaging stopped: {exc}\n")
    print(f"Created {len(files)} integrity-checked files in {args.dest}")
    print("Review before publication. No source PDF, raw provider responses, or .env was copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
