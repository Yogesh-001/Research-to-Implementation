"""Load local extraction or pending-revision checkpoints without bypassing review.

Resume creates a new run, never modifies the original artifacts. It re-indexes
the same PDF and revalidates the saved extraction before any model call.
"""

from dataclasses import dataclass
import json
from pathlib import Path

from pipeline.contracts import StageError
from pipeline.source_contract import validate_grounded_specs, validate_review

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


def load_resume_checkpoint(directory, current_report, current_index, pages):
    directory = Path(directory)
    previous = _read_json(directory / "report.json")
    if not isinstance(previous, dict) or previous.get("status") not in ("failed", "pending"):
        raise StageError(STAGE, "resume requires a failed or interrupted run, not a blocked or completed run")
    for field in ("source_sha256", "model", "source_review_model", "source_contract_version", "rendered_pdf_pages"):
        if field not in previous or field not in current_report or previous[field] != current_report[field]:
            raise StageError(STAGE, f"checkpoint mismatch: {field}")
    if _read_json(directory / "source-index.json") != current_index:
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
    raw = _read_json(directory / f"specs-attempt-{attempt}.json")
    validated = validate_grounded_specs(raw, pages, require_source_ids=True)
    if len(validated["facts"]) != count:
        raise StageError(STAGE, "saved extraction fact count differs from the prior run")
    if record.get("status") == "revision_required":
        if attempt != 1:
            raise StageError(STAGE, "the permitted specification revision has already been used")
        prior_review = _read_json(directory / "review-attempt-1.json")
        review = validate_review(prior_review, validated, pages, require_source_ids=True)
        if review["status"] != "revision_required":
            raise StageError(STAGE, "saved review does not match the pending revision status")
        return ResumeCheckpoint("pending_revision", 2, validated, review)
    return ResumeCheckpoint("grounded_extraction", attempt, validated)


def load_extraction_checkpoint(directory, current_report, current_index, pages):
    """Compatibility helper for callers that only accept an extraction checkpoint."""
    checkpoint = load_resume_checkpoint(directory, current_report, current_index, pages)
    if checkpoint.mode != "grounded_extraction":
        raise StageError(STAGE, "checkpoint requires a revision; use revision-aware resume")
    return checkpoint.attempt, checkpoint.specs

