"""Load completed checkpoints without bypassing source review.

Resume creates a new run, never modifies the original artifacts. It re-indexes
the same PDF and revalidates the saved extraction before any model call.
"""

from dataclasses import dataclass
import json
import hashlib
import copy
from pathlib import Path

from pipeline.contracts import StageError
from pipeline.source_contract import validate_grounded_specs, validate_review, bind_research_contract

STAGE = "Resume Checkpoint"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StageError(STAGE, f"cannot read {path.name}") from None


@dataclass
class ResumeCheckpoint:
    mode: str
    attempt: int
    specs: dict
    review: dict | None = None
    blueprint: dict | None = None


def load_resume_checkpoint(directory, current_report, current_index, pages):
    directory = Path(directory)
    previous = _read_json(directory / "report.json")
    if not isinstance(previous, dict) or previous.get("status") not in ("failed", "pending"):
        raise StageError(STAGE, "resume requires a failed or interrupted run, not a blocked or completed run")
    for field in ("source_sha256", "model", "source_review_model", "source_contract_version", "rendered_pdf_pages"):
        if field not in previous or field not in current_report or previous[field] != current_report[field]:
            raise StageError(STAGE, f"checkpoint mismatch: {field}")
    # New runs record artifact digests. Older extraction checkpoints remain
    # usable after the same strict source/contract checks.
    manifest = previous.get("checkpoint_sha256")
    if manifest is not None and not isinstance(manifest, dict):
        raise StageError(STAGE, "invalid checkpoint digest manifest")

    def artifact(name):
        path = directory / name
        if manifest is not None:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                raise StageError(STAGE, f"cannot read {name}") from None
            if manifest.get(name) != digest:
                raise StageError(STAGE, f"checkpoint artifact digest mismatch: {name}")
        return _read_json(path)

    if artifact("source-index.json") != current_index:
        raise StageError(STAGE, "source index differs from current PDF extraction")
    attempts = previous.get("specification_attempts")
    if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], dict):
        raise StageError(STAGE, "no completed extraction checkpoint")
    record = attempts[-1]
    attempt = record.get("attempt")
    if type(attempt) is not int or attempt not in (1, 2):
        raise StageError(STAGE, "invalid extraction attempt number")
    if record.get("status") == "invalid_source_contract":
        raise StageError(STAGE, "most recent extraction failed source grounding; start a new run")
    count = record.get("grounded_fact_count")
    if type(count) is not int or count < 1:
        raise StageError(STAGE, "the prior run did not complete local source validation")
    raw = artifact(f"specs-attempt-{attempt}.json")
    validated = validate_grounded_specs(raw, pages, require_source_ids=True)
    if len(validated["facts"]) != count:
        raise StageError(STAGE, "saved extraction fact count differs from the prior run")
    if record.get("status") == "revision_required":
        if attempt != 1:
            raise StageError(STAGE, "the permitted specification revision has already been used")
        prior_review = artifact("review-attempt-1.json")
        review = validate_review(prior_review, validated, pages, require_source_ids=True)
        if review["status"] != "revision_required":
            raise StageError(STAGE, "saved review does not match the pending revision status")
        return ResumeCheckpoint("pending_revision", 2, validated, review)
    if record.get("status") == "model_review_accepted":
        if previous.get("specification_review") != "model_review_accepted":
            raise StageError(STAGE, "saved review status does not match accepted checkpoint")
        review = validate_review(artifact(f"review-attempt-{attempt}.json"), validated, pages,
                                 require_source_ids=True)
        if review["status"] != "model_review_accepted":
            raise StageError(STAGE, "saved review is not accepted")
        # Verify both canonical files agree with the previously reviewed attempt.
        if artifact("specs.json") != validated or artifact("spec-review.json") != review:
            raise StageError(STAGE, "accepted specification/review files differ from saved attempt")
        if (manifest is not None and "blueprint.json" in manifest) or (
            manifest is None and (directory / "blueprint.json").is_file()
        ):
            blueprint = artifact("blueprint.json")
            rebound = bind_research_contract(copy.deepcopy(blueprint), validated)
            if rebound != blueprint:
                raise StageError(STAGE, "saved blueprint research contract differs from reviewed facts")
            return ResumeCheckpoint("accepted_blueprint", attempt, validated, review, blueprint)
        return ResumeCheckpoint("accepted_review", attempt, validated, review)
    return ResumeCheckpoint("grounded_extraction", attempt, validated)


def load_extraction_checkpoint(directory, current_report, current_index, pages):
    """Compatibility helper for callers that only accept an extraction checkpoint."""
    checkpoint = load_resume_checkpoint(directory, current_report, current_index, pages)
    if checkpoint.mode != "grounded_extraction":
        raise StageError(STAGE, "checkpoint has completed review work; use stage-aware resume")
    return checkpoint.attempt, checkpoint.specs


