"""Load a local extraction checkpoint without bypassing source review.

Resume creates a new run, never modifies the original artifacts. It re-indexes
the same PDF and revalidates the saved extraction before any model call.
"""

import json
from pathlib import Path

from pipeline.contracts import StageError
from pipeline.source_contract import validate_grounded_specs

STAGE = "Resume Checkpoint"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StageError(STAGE, f"cannot read {path.name}") from None


def load_extraction_checkpoint(directory, current_report, current_index, pages):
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
    if record.get("status") in ("revision_required", "invalid_source_contract"):
        raise StageError(STAGE, "most recent extraction was rejected; start a new run")
    count = record.get("grounded_fact_count")
    if type(count) is not int or count < 1:
        raise StageError(STAGE, "the prior run did not complete local source validation")
    raw = _read_json(directory / f"specs-attempt-{attempt}.json")
    validated = validate_grounded_specs(raw, pages, require_source_ids=True)
    if len(validated["facts"]) != count:
        raise StageError(STAGE, "saved extraction fact count differs from the prior run")
    return attempt, validated
