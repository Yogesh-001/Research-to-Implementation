"""Build the distributable skill from an explicit allowlist (no local run data)."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "SKILL.md", "requirements-skill.txt",
    "references/workflow.md", "references/validation.md",
    "pipeline/__init__.py", "pipeline/host_workflow.py", "pipeline/contracts.py",
    "pipeline/source_contract.py", "pipeline/pdf_ingestion.py", "pipeline/repair_candidate.py",
    "pipeline/api_transport.py", "knowledge/pytorch_patterns.json",
    "benchmarks/validate_rmsnorm.py", "benchmarks/rmsnorm_regression.py",
    "benchmarks/validate_rope.py", "benchmarks/rope_reference.py", "benchmarks/validate_se.py",
]


def package(destination):
    files = list(FILES)
    for case in ("rmsnorm-repair", "rope-repair", "senet"):
        base = ROOT / "examples" / case
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        files.append(f"examples/{case}/manifest.json")
        for name, expected in manifest["files_sha256"].items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid example path")
            data = (base / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Example digest mismatch: {case}/{name}")
            files.append(f"examples/{case}/{relative.as_posix()}")
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(ROOT / name, name)
    if destination.stat().st_size >= 50_000_000:
        destination.unlink()
        raise ValueError("Skill exceeds 50 MB limit")
    print(f"Packaged {len(files)} files, {destination.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    package(parser.parse_args().destination)
