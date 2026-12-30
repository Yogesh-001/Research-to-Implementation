"""Collect the reviewed SENet host-native case without running its candidate."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pipeline.contracts import require_code
from pipeline.host_workflow import load_state
from pipeline.source_contract import bind_research_contract, validate_grounded_specs, validate_review

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {
    "se_bottleneck_dimensions", "se_zero_weights_half_gate",
    "se_scalar_reference_multiple_shapes", "se_batch_independence",
    "se_spatial_permutation_equivariance", "se_cross_channel_coupling",
    "se_input_and_weight_gradients",
}
ADAPTER = {"class_name": "SEBlock", "channels_arg": "channels",
           "ratio_arg": "reduction", "w1": "excitation.0", "w2": "excitation.2"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_report(report, candidate_name, candidate_hash):
    require(report.get("candidate") == candidate_name, "Report candidate filename mismatch")
    require(report.get("candidate_sha256") == candidate_hash, "Report candidate digest mismatch")
    require(report.get("profile") == "se-core" and report.get("adapter") == ADAPTER,
            "Unexpected SE benchmark profile or adapter")
    require(report.get("execution") == "manual_trusted_local_not_isolated",
            "Unexpected execution mode")
    require(report.get("status") == "targeted_checks_passed"
            and type(report.get("passed")) is int and report["passed"] == 7
            and type(report.get("total")) is int and report["total"] == 7,
            "Expected seven passing targeted checks")
    checks = report.get("checks")
    require(isinstance(checks, list) and len(checks) == 7
            and all(isinstance(c, dict) and c.get("passed") is True and "detail" in c for c in checks)
            and {c.get("name") for c in checks} == CHECKS, "Missing, duplicate or failed check")
    require(isinstance(report.get("torch_version"), str) and bool(report["torch_version"].strip()),
            "Missing PyTorch version")


def collect(run, paper, candidate, report_path, destination):
    state = load_state(run)
    require(state.get("mode") == "host_native" and state.get("stage") == "generated_unverified"
            and state.get("runtime_executed") is False and state.get("mathematically_verified") is False,
            "Expected completed host-native generation checkpoint")
    original = obj(ROOT / "examples/senet/manifest.json")
    paper_hash = sha(paper.read_bytes())
    require(paper_hash == state.get("source_sha256") == original["paper"]["pdf_sha256"],
            "Source PDF digest does not match the checkpoint and SENet v1 reference")
    attempt = state["spec_attempt"]
    required = {"pages.json", f"specs-{attempt}.json", f"review-{attempt}.json",
                "blueprint.json", "implementation.py.txt"}
    require(required <= state["artifacts"].keys(), "Checkpoint is missing required artifacts")
    pages = obj(run / "pages.json")
    specs = validate_grounded_specs(obj(run / f"specs-{attempt}.json"), pages, require_source_ids=True)
    review = validate_review(obj(run / f"review-{attempt}.json"), specs, pages, require_source_ids=True)
    require(review["status"] == "model_review_accepted", "Specification review not accepted")
    blueprint = bind_research_contract(obj(run / "blueprint.json"), specs)
    code = candidate.read_bytes()
    code_hash = sha(code)
    require(code_hash == state["artifacts"]["implementation.py.txt"], "Exported candidate digest mismatch")
    require_code(code.decode("utf-8-sig"), blueprint)
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes.decode("utf-8-sig"))
    check_report(report, candidate.name, code_hash)
    count = len(specs["facts"])
    readme = f"""# SENet: host-native Codex run

Paper: [Squeeze-and-Excitation Networks (arXiv v1)](https://arxiv.org/abs/1709.01507v1).

The developer reports using Codex's own reasoning to implement the paper through
SKILL.md, without a separate model API key. The accepted generation checkpoint
contains {count} source-grounded facts, all accepted by the model review.
The exported code matches the checkpoint. The separate trusted-local CPU
benchmark passed 7/7 SE-core checks using PyTorch {report["torch_version"]}.

The raw benchmark report names the original local candidate ({candidate.name});
implementation.py.txt contains those exact bytes. The manifest records the
candidate and report hashes. Source review is not independent mathematical proof.
The benchmark covers the SE recalibration block (equations 2–4), not the full
classifier architectures, training convergence or ImageNet accuracy. The local
execution was manually trusted, not sandboxed. This is developer-provided
evidence checked for consistency, not independently authenticated execution.

No paper text or raw model responses are published with this example.
"""
    files = {"README.md": readme.encode("utf-8"), "implementation.py.txt": code,
             "validation.json": report_bytes}
    manifest = {
        "case": "senet-host-native",
        "paper": original["paper"],
        "workflow": {"mode": "host_native", "host": "Codex (developer-reported)",
                     "separate_model_api": "not used (developer-reported)",
                     "generation_status": state["stage"],
                     "grounded_facts": count, "supported_facts": len(review["fact_checks"]),
                     "specification_review": review["status"],
                     "checkpoint_sha256": sha((run / "state.json").read_bytes()),
                     "runtime_executed_during_generation": False},
        "benchmark": {"path": "benchmarks/validate_se.py", "profile": report["profile"],
                      "scope": "SE block equations 2-4 only", "passed": 7, "total": 7,
                      "adapter": ADAPTER, "torch_version": report["torch_version"],
                      "execution": report["execution"]},
        "candidate": {"original_filename": candidate.name, "archived_filename": "implementation.py.txt",
                      "candidate_sha256": code_hash},
        "files_sha256": {name: sha(data) for name, data in files.items()},
        "scope": "Locally checked evidence; not independently authenticated or full mathematical verification.",
    }
    files["manifest.json"] = encode(manifest)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    print(f"Collected {len(files)} integrity-checked files in {destination}")
    print(f"Source review: {count}/{count}; SE-core: 7/7; candidate SHA-256: {code_hash}")
    print("Review the ZIP before sharing; no source PDF, raw model response or credentials included.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        collect(args.run, args.paper, args.candidate, args.report, args.destination)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Collection stopped: {exc}\n")
