"""Package the reviewed RoPE repair experiment without running code or a model."""

import argparse
import difflib
import json
from pathlib import Path
import re

from benchmarks.package_rmsnorm_case import check_validation, digest, normal_text, read_json, require

SUMMARY = Path(__file__).resolve().parents[1] / "docs/evidence/rope-v2-repair.json"
APPROVAL = "RotaryPositionEmbedding._build_cache"
BUNDLE_README = """# RoPE repair experiment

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
"""


def collect(run_dir, repair_name, paper_path, expected):
    require(re.fullmatch(r"repair-[0-9]{2,4}", repair_name), "Invalid repair directory name")
    repair = run_dir / repair_name
    files = {
        "before/implementation.py.txt": (run_dir / "implementation.py.txt").read_bytes(),
        "before/rope-validation.json": (run_dir / "rope-validation.json").read_bytes(),
        "after/implementation.py.txt": (repair / "implementation.py.txt").read_bytes(),
        "after/rope-validation.json": (repair / "rope-validation.json").read_bytes(),
        "repair.diff": (repair / "repair.diff").read_bytes(),
        "repair-report.json": (repair / "repair-report.json").read_bytes(),
    }
    before, after = (digest(files[f"{phase}/implementation.py.txt"]) for phase in ("before", "after"))
    require(before == expected["original"]["candidate_sha256"], "Original candidate hash mismatch")
    require(after == expected["repaired"]["candidate_sha256"], "Repaired candidate hash mismatch")
    validation = read_json(files["before/rope-validation.json"])
    check_validation(validation, expected["original"], expected["checks"], "before", expected["environment"])
    check_validation(read_json(files["after/rope-validation.json"]), expected["repaired"],
                     expected["checks"], "after", expected["environment"])

    generation = read_json((run_dir / "report.json").read_bytes())
    require(generation.get("status") == "generated_unverified"
            and generation.get("specification_review") == "model_review_accepted",
            "Unexpected generation status")
    paper_hash = digest(paper_path.read_bytes())
    require(generation.get("source_sha256") == paper_hash, "Source paper digest mismatch")

    report = read_json(files["repair-report.json"])
    require(report.get("status") == "repaired_unverified" and report.get("executed") is False
            and report.get("mathematically_verified") is False, "Unexpected repair status")
    require(report.get("original_candidate_sha256") == before, "Repair original digest mismatch")
    require(report.get("repaired_candidate_sha256") == after, "Repair candidate digest mismatch")
    require(report.get("source_pdf_sha256") == paper_hash, "Repair source digest mismatch")
    require(report.get("original_checks") == {"passed": expected["original"]["passed"],
                                             "total": expected["original"]["total"]}
            and report.get("failed_checks") == [c["name"] for c in validation["checks"] if not c["passed"]],
            "Repair evidence verdict mismatch")
    require(report.get("proposal_origin") == "saved_attempt"
            and report.get("allowed_private_helper_extensions") == [APPROVAL],
            "Expected explicitly approved saved-proposal replay")
    prior_name = report.get("reused_attempt")
    require(isinstance(prior_name, str) and re.fullmatch(r"repair-[0-9]{2,4}", prior_name)
            and prior_name != repair_name, "Invalid saved repair reference")
    prior = run_dir / prior_name
    prior_report = (prior / "repair-report.json").read_bytes()
    prior_meta = read_json(prior_report)
    require(prior_meta.get("status") == "repair_failed"
            and prior_meta.get("original_candidate_sha256") == before
            and prior_meta.get("source_pdf_sha256") == paper_hash
            and prior_meta.get("error") == f"Candidate Repair: repair changed existing method interface: {APPROVAL}",
            "Saved attempt does not match the recorded interface rejection")
    require(isinstance(report.get("model"), str) and bool(report["model"].strip())
            and prior_meta.get("model") == report["model"], "Repair model mismatch")
    for directory in (prior, repair):
        require(read_json((directory / "validation-evidence.json").read_bytes()) == validation,
                "Saved validation evidence mismatch")
    raw = (repair / "repair-response.txt").read_bytes()
    require(raw == (prior / "repair-response.txt").read_bytes()
            and digest(raw) == report.get("proposal_sha256"), "Saved proposal digest mismatch")

    actual_diff = "".join(difflib.unified_diff(
        normal_text(files["before/implementation.py.txt"]).splitlines(keepends=True),
        normal_text(files["after/implementation.py.txt"]).splitlines(keepends=True),
        fromfile="original", tofile="proposed_repair"))
    require(normal_text(files["repair.diff"]) == actual_diff, "Saved diff does not match candidate files")

    # Only the report of the rejected attempt is copied; raw responses stay local.
    files["rejected-repair-report.json"] = prior_report
    manifest = {
        "case": "rope-v2-repair",
        "paper": {**expected["paper"], "pdf_sha256": paper_hash},
        "environment": {**expected["environment"], "repair_model": report["model"]},
        "before": expected["original"], "after": expected["repaired"],
        "proposal_sha256": report["proposal_sha256"],
        "files_sha256": {name: digest(data) for name, data in files.items()},
        "scope": "Integrity-checked local artifacts, not independently authenticated execution or full paper reproduction.",
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["README.md"] = BUNDLE_README.encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--repair", default="repair-02")
    parser.add_argument("--paper", type=Path, required=True, help="Original local PDF; checked but not copied")
    parser.add_argument("--dest", type=Path, default=Path("examples/rope-repair"))
    args = parser.parse_args()
    try:
        require(not args.dest.exists(), "Destination already exists; refusing to overwrite")
        files = collect(args.run_dir, args.repair, args.paper, read_json(SUMMARY.read_bytes()))
        args.dest.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            dest = args.dest / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Packaging stopped: {exc}\n")
    print(f"Created {len(files)} integrity-checked files in {args.dest}")
    print("Review before publication. No source PDF, raw provider responses, or .env was copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
