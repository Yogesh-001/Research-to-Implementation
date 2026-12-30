"""File-based research workflow for a coding agent that supplies its own reasoning.

No model client, embedding download or generated-code execution is used here.
One host should write to a run directory at a time.
"""
import argparse
import base64
import difflib
import hashlib
import json
import re
from pathlib import Path
import tempfile

from pipeline.contracts import StageError, require_code
from pipeline.source_contract import (
    bind_research_contract, format_pages, parse_image_pages, source_index,
    validate_grounded_specs, validate_review,
)
from pipeline.repair_candidate import apply_repair, validated_evidence

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        file.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fail(reason):
    raise StageError("Host workflow", reason)


def load_state(run):
    state = read_json(run / "state.json")
    if state.get("version") != VERSION:
        fail("unsupported checkpoint version")
    for name, expected in state["artifacts"].items():
        if Path(name).name != name or not (run / name).is_file():
            fail(f"checkpoint artifact missing: {name}")
        if digest((run / name).read_bytes()) != expected:
            fail(f"checkpoint artifact changed: {name}")
    return state


def commit(run, state, files, stage):
    for name, data in files.items():
        if Path(name).name != name or name in state["artifacts"]:
            fail(f"cannot replace a committed artifact: {name}")
        atomic_write(run / name, data)
        state["artifacts"][name] = digest(data)
    state["stage"] = stage
    atomic_write(run / "state.json", json_bytes(state))
    return state


def ingest(pdf, run, image_pages):
    from pipeline.pdf_ingestion import PDFIngestion

    original_hash = digest(pdf.read_bytes())
    with PDFIngestion(pdf) as doc:
        pages = doc.extract_pages()
        index = source_index(pages)
        labelled = format_pages(pages)
        images = doc.extract_page_images(image_pages=image_pages)
    if digest(pdf.read_bytes()) != original_hash:
        fail("source PDF changed during ingestion")
    state = {
        "version": VERSION, "stage": "new", "source_pdf": pdf.name,
        "source_sha256": original_hash, "image_pages": image_pages,
        "spec_attempt": 1, "artifacts": {}, "runtime_executed": False,
        "mathematically_verified": False, "mode": "host_native",
    }
    files = {"pages.json": json_bytes(pages), "source-index.json": json_bytes(index),
             "paper.txt": labelled.encode("utf-8")}
    files.update({f"page-{n:03d}.png": base64.b64decode(image)
                  for n, image in zip(image_pages, images)})
    run.mkdir(parents=True, exist_ok=False)
    return commit(run, state, files, "specification")


def retrieve_patterns(specs):
    """Small offline lexical ranker; engineering hints, never paper evidence."""
    patterns = read_json(ROOT / "knowledge" / "pytorch_patterns.json")["patterns"]
    def tokens(value):
        return set(re.findall(r"[a-z0-9]+", value.lower()))
    query = tokens(json.dumps(specs, ensure_ascii=False))
    ranked = sorted(patterns, key=lambda p: (-len(query & tokens(
        p["content"] + " " + " ".join(p["tags"]) + " " + p["category"])), p["id"]))
    return {"method": "offline_lexical_overlap", "patterns": ranked[:3]}


def object_input(path):
    value = read_json(path)
    if not isinstance(value, dict):
        fail("proposal must be a JSON object")
    return value


def advance(run, action, proposal):
    state = load_state(run)
    stage = state["stage"]
    if stage != action:
        fail(f"expected {stage}, not {action}")
    attempt = state["spec_attempt"]
    pages = read_json(run / "pages.json")
    if action == "specification":
        specs = validate_grounded_specs(object_input(proposal), pages, require_source_ids=True)
        return commit(run, state, {f"specs-{attempt}.json": json_bytes(specs)}, "review")
    specs = read_json(run / f"specs-{attempt}.json")
    if action == "review":
        review = validate_review(object_input(proposal), specs, pages, require_source_ids=True)
        files = {f"review-{attempt}.json": json_bytes(review)}
        if review["status"] == "model_review_accepted":
            files["retrieval.json"] = json_bytes(retrieve_patterns(specs))
            return commit(run, state, files, "blueprint")
        if attempt == 1:
            state["spec_attempt"] = 2
            return commit(run, state, files, "specification")
        return commit(run, state, files, "blocked_specification")
    if action == "blueprint":
        blueprint = bind_research_contract(object_input(proposal), specs)
        return commit(run, state, {"blueprint.json": json_bytes(blueprint)}, "candidate")
    if action == "candidate":
        code = proposal.read_text(encoding="utf-8-sig")
        require_code(code, read_json(run / "blueprint.json"))
        return commit(run, state, {"implementation.py.txt": code.encode("utf-8")}, "generated_unverified")
    fail("unknown action")


def repair(run, proposal, validation, allow_helpers):
    state = load_state(run)
    if state["stage"] not in ("generated_unverified", "repaired_unverified"):
        fail("repair requires generated candidate")
    # Each repair attempt works from the original, or the latest accepted repair.
    number = state.get("repairs", 0) + 1
    if number > 2:
        fail("two repair attempts already saved; review manually")
    candidate_name = state.get("latest_candidate", "implementation.py.txt")
    original = (run / candidate_name).read_bytes()
    report = object_input(validation)
    checks = validated_evidence(report, candidate_name, digest(original))
    edits = object_input(proposal)
    repaired = apply_repair(original.decode("utf-8"), edits, read_json(run / "blueprint.json"),
                            allow_private_helper_extensions=allow_helpers)
    name = f"repair-{number:02d}.py.txt"
    patch = "".join(difflib.unified_diff(original.decode("utf-8").splitlines(True),
                    repaired.splitlines(True), fromfile=candidate_name, tofile=name))
    metadata = {
        "status": "repaired_unverified", "original_candidate_sha256": digest(original),
        "repaired_candidate_sha256": digest(repaired.encode("utf-8")),
        "failed_checks": [c["name"] for c in checks if not c["passed"]],
        "engineering_assumptions": edits["engineering_assumptions"],
        "edit_reasons": [e["reason"] for e in edits["edits"]],
        "approved_private_helper_extensions": allow_helpers,
        "runtime_executed": False, "mathematically_verified": False,
    }
    state["repairs"] = number
    state["latest_candidate"] = name
    return commit(run, state, {name: repaired.encode("utf-8"),
        f"repair-{number:02d}.diff": patch.encode("utf-8"),
        f"repair-{number:02d}-report.json": json_bytes(metadata),
        f"repair-{number:02d}-evidence.json": json_bytes(report)}, "repaired_unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("ingest")
    start.add_argument("pdf", type=Path)
    start.add_argument("--image-pages", default="")
    start.add_argument("--run", type=Path, required=True)
    status = sub.add_parser("status")
    status.add_argument("--run", type=Path, required=True)
    for name in ("specification", "review", "blueprint", "candidate", "repair"):
        command = sub.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--input", type=Path, required=True)
        if name == "repair":
            command.add_argument("--validation-report", type=Path, required=True)
            command.add_argument("--allow-private-helper-extension", action="append", default=[])
    args = parser.parse_args()
    try:
        if args.action == "ingest":
            state = ingest(args.pdf, args.run, parse_image_pages(args.image_pages))
        elif args.action == "status":
            state = load_state(args.run)
        elif args.action == "repair":
            state = repair(args.run, args.input, args.validation_report, args.allow_private_helper_extension)
        else:
            state = advance(args.run, args.action, args.input)
        print(json.dumps(state, indent=2))
        return 1 if state["stage"] == "blocked_specification" else 0
    except (StageError, OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"Stopped: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
