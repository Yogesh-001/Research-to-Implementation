"""Paper-to-implementation orchestration with an evidence gate and no execution."""

import hashlib
import json
from pathlib import Path
from typing import Callable
from uuid import uuid4

from config import OUTPUT_DIR, get_model_name
from dataclasses import asdict
from pipeline.api_transport import api_policy
from pipeline.contracts import StageError, json_object
from pipeline.checkpoints import load_resume_checkpoint
from pipeline.source_contract import (
    format_pages, source_index, validate_grounded_specs, validate_review, bind_research_contract, revision_feedback,
)
from pipeline.pdf_ingestion import PDFIngestion
from pipeline.agents import (
    ResearchAnalystAgent, SpecificationReviewerAgent, SoftwareArchitectAgent,
    CodeEngineerAgent, ValidationCriticAgent,
)


class PipelineState:
    def __init__(self):
        self.filename = ""
        self.specs = {}
        self.spec_review = {}
        self.blueprint = {}
        self.generated_code = ""
        self.final_code = ""
        self.validation_history = []
        self.success = False  # Reserved for independent verification.
        self.status = "pending"
        self.retries_used = 0
        self.output_path = None
        self.report_path = None


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ResearchToCodeOrchestrator:
    def __init__(self, log_callback: Callable[[str, str], None] | None = None):
        self.log_callback = log_callback
        self.analyst = ResearchAnalystAgent()
        self.reviewer = SpecificationReviewerAgent()
        self.architect = SoftwareArchitectAgent()
        self.engineer = CodeEngineerAgent()
        self.critic = ValidationCriticAgent()

    def _log(self, agent, msg):
        if self.log_callback:
            self.log_callback(agent, msg)
        else:
            print(f"[{agent}] {msg}")

    def run(self, pdf_path: str | Path, *, image_pages=None, resume_from=None) -> PipelineState:
        state = PipelineState()
        pdf_path = Path(pdf_path)
        state.filename = pdf_path.name
        directory = OUTPUT_DIR / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        state.report_path = directory / "report.json"

        def save(name, value):
            path = directory / name
            temp = path.with_name(path.name + ".tmp")
            temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
            if name != "report.json":
                report["checkpoint_sha256"][name] = _sha256(path)

        report = {
            "status": "pending", "success": False, "runtime_executed": False,
            "mathematically_verified": False, "source_pdf": state.filename,
            "model": get_model_name(), "specification_review": "not_started",
            "source_review_model": getattr(self.reviewer, "model", get_model_name()),
            "specification_attempts": [],
            "checkpoint_sha256": {},
            "api_policy": asdict(api_policy()),
        }
        # Mocked tests may supply a reviewer without a serializable model name.
        if not isinstance(report["source_review_model"], str):
            report["source_review_model"] = get_model_name()
        stage = "PDF Ingestion"
        save("report.json", report)
        self._log("System", f"Run artifacts: {directory}")
        try:
            self._log(stage, f"Reading {pdf_path.name}...")
            report["source_sha256"] = _sha256(pdf_path)
            with PDFIngestion(pdf_path) as pdf:
                payload = pdf.get_ingestion_payload(max_pages=0, image_pages=image_pages)
            pages, images = payload["pages"], payload["page_images"]
            numbers = payload["image_pages"]
            paper_text = format_pages(pages)
            index = source_index(pages)
            save("source-index.json", index)
            report.update({
                "paper_pages": payload["page_count"],
                "text_pages_supplied": len(pages),
                "pages_without_extractable_text": [i for i, p in enumerate(pages, 1) if not p.strip()],
                "text_characters_supplied": len(paper_text),
                "rendered_pages_supplied": len(images),
                "rendered_pdf_pages": numbers,
                "source_segments": len(index),
                "input_mode": "text_and_selected_images" if numbers else "text_only",
                "source_contract_version": "source_ids_v1",
            })
            self._log("PDF Ingestion", f"Indexed {len(index)} source segments across {len(pages)} pages; rendered {len(images)} selected pages.")
            # At most one re-extraction with feedback; resume preserves the existing
            # extraction attempt number. Completed reviews are revalidated locally before reuse.
            feedback = None
            resume_specs = None
            start_attempt = 1
            resume_blueprint = None
            if resume_from is not None:
                stage = "Resume Checkpoint"
                checkpoint = load_resume_checkpoint(resume_from, report, index, pages)
                start_attempt = checkpoint.attempt
                report["resumed_from"] = str(Path(resume_from).resolve())
                report["resume_mode"] = checkpoint.mode
                report["resumed_extraction_attempt"] = start_attempt
                if checkpoint.mode == "pending_revision":
                    # Preserve the original reviewed extraction as attempt 1.
                    # Do not call the reviewer again until the revision is ready.
                    save("specs-attempt-1.json", checkpoint.specs)
                    save("review-attempt-1.json", checkpoint.review)
                    report["specification_attempts"].append({
                        "attempt": 1,
                        "status": "revision_required",
                        "grounded_fact_count": len(checkpoint.specs["facts"]),
                        "reused_extraction": True,
                        "reused_review": True,
                        "origin_run": report["resumed_from"],
                    })
                    feedback = revision_feedback(checkpoint.specs, checkpoint.review)
                    self._log(stage, "Reusing the completed review; continuing directly with the remaining specification revision.")
                elif checkpoint.mode in ("accepted_review", "accepted_blueprint"):
                    state.specs = checkpoint.specs
                    state.spec_review = checkpoint.review
                    resume_blueprint = checkpoint.blueprint
                    report["specification_review"] = "model_review_accepted"
                    report["grounded_fact_count"] = len(state.specs["facts"])
                    report["specification_attempts"].append({
                        "attempt": start_attempt, "status": "model_review_accepted",
                        "grounded_fact_count": len(state.specs["facts"]),
                        "reused_extraction": True, "reused_review": True,
                        "origin_run": report["resumed_from"],
                    })
                    save(f"specs-attempt-{start_attempt}.json", state.specs)
                    save(f"review-attempt-{start_attempt}.json", state.spec_review)
                    save("specs.json", state.specs)
                    save("spec-review.json", state.spec_review)
                    self._log(stage, "Reusing the accepted source review after local contract checks.")
                    if resume_blueprint is not None:
                        save("blueprint.json", resume_blueprint)
                        report["reused_blueprint"] = True
                        self._log(stage, "Reusing the saved blueprint after checking its research contract.")
                    save("report.json", report)
                else:
                    resume_specs = checkpoint.specs
                    self._log(stage, f"Reusing {len(resume_specs['facts'])} locally checked facts; source/model review remains required.")
            if not state.spec_review:
                report["specification_review"] = "in_progress"
                save("report.json", report)
                for attempt in range(start_attempt, 3):
                    stage = "Research Analyst"
                    reused = resume_specs is not None and attempt == start_attempt
                    if reused:
                        specs = resume_specs
                    else:
                        self._log(stage, f"Extracting source-grounded specifications (attempt {attempt}/2)...")
                        specs = self.analyst.analyze_paper(pages, images, feedback=feedback, image_pages=numbers)
                    save(f"specs-attempt-{attempt}.json", specs)
                    record = {"attempt": attempt, "reused_extraction": reused}
                    report["specification_attempts"].append(record)
                    stage = "Research Grounding"
                    try:
                        specs = validate_grounded_specs(specs, pages, require_source_ids=True)
                    except StageError as exc:
                        record["status"] = "invalid_source_contract"
                        record["error"] = str(exc)
                        feedback = {"error": str(exc), "prior_specs": specs}
                    else:
                        record["grounded_fact_count"] = len(specs["facts"])
                        record["status"] = "grounded_pending_review"
                        record["review_requests"] = []
                        stage = "Specification Reviewer"
                        review_feedback = None
                        # Retry only malformed review responses, once. Transport
                        # retries are bounded separately; an exhausted request stops.
                        for review_attempt in (1, 2):
                            request_record = {"attempt": review_attempt, "status": "requested"}
                            record["review_requests"].append(request_record)
                            save("report.json", report)
                            self._log(stage, f"Reviewing {len(specs['facts'])} source-grounded facts (review {review_attempt}/2)...")
                            raw = self.reviewer.request_review(
                                specs, pages, images, image_pages=numbers, feedback=review_feedback
                            )
                            raw_filename = f"review-response-{attempt}-{review_attempt}.txt"
                            (directory / raw_filename).write_text(raw if isinstance(raw, str) else repr(raw), encoding="utf-8")
                            request_record["response_file"] = raw_filename
                            try:
                                parsed = json_object(raw, stage)
                                review = validate_review(parsed, specs, pages, require_source_ids=True)
                            except StageError as exc:
                                request_record["status"] = "invalid_review_contract"
                                request_record["error"] = str(exc)
                                record["status"] = "invalid_review_contract"
                                save("report.json", report)
                                if review_attempt == 2:
                                    raise StageError(stage, "review format invalid after two requests; resume this extraction after inspecting the saved responses") from None
                                # Bound the repair feedback; the full response remains on disk.
                                previous = raw if isinstance(raw, str) else repr(raw)
                                review_feedback = {
                                    "error": str(exc),
                                    "previous_response": previous[:20_000],
                                    "previous_response_truncated": len(previous) > 20_000,
                                }
                                self._log(stage, "Invalid review response format; retrying review once, without re-extracting.")
                                continue
                            request_record["status"] = review["status"]
                            save(f"review-attempt-{attempt}.json", review)
                            break
                        record["status"] = review["status"]
                        if review["status"] == "model_review_accepted":
                            state.specs = specs
                            state.spec_review = review
                            report["specification_review"] = review["status"]
                            report["grounded_fact_count"] = len(specs["facts"])
                            save("specs.json", specs)
                            save("spec-review.json", review)
                            save("report.json", report)
                            break
                        feedback = revision_feedback(specs, review)
                    save("report.json", report)
                    if attempt == 1:
                        self._log("System", "Specification needs revision. Re-extracting once from the source.")
                else:
                    report["specification_review"] = "blocked"
                    raise StageError("Specification Reviewer", "source grounding or model review did not accept the specification after two attempts")

            self._log("Specification Reviewer", "Source/model review accepted; independent mathematical verification remains pending.")
            stage = "Software Architect"
            if resume_blueprint is None:
                self._log(stage, "Mapping grounded facts to the PyTorch blueprint...")
                state.blueprint = bind_research_contract(self.architect.design_blueprint(state.specs), state.specs)
                save("blueprint.json", state.blueprint)
            else:
                state.blueprint = resume_blueprint
            save("report.json", report)
            stage = "Code Engineer"
            self._log(stage, "Generating PyTorch candidate from the grounded contract...")
            state.generated_code = self.engineer.generate_code(state.blueprint)
            state.final_code = state.generated_code
            stage = "Validation Critic"
            self._log(stage, "Checking structure without executing the candidate...")
            result = self.critic.validate_code(state.final_code, state.blueprint)
            state.validation_history.append(result)
            if result["status"] != "generated_unverified":
                raise StageError(stage, result["error_analysis"])
            state.status = result["status"]
            state.output_path = directory / "implementation.py.txt"
            state.output_path.write_text(state.final_code, encoding="utf-8")
            report["status"] = state.status
            report["static_checks"] = result
            save("report.json", report)
            self._log("System", f"Generated an unverified candidate. Artifacts: {directory}")
            return state
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "blocked_specification" if report["specification_review"] == "blocked" else "failed"
            if report["specification_review"] == "in_progress":
                report["specification_review"] = "failed"
            report["failed_stage"] = stage
            report["error"] = str(exc) if isinstance(exc, StageError) else type(exc).__name__
            save("report.json", report)
            self._log("System", f"Stopped at {stage}. See {state.report_path}")
            if isinstance(exc, KeyboardInterrupt):
                self._log("System", "Interrupted. Completed checkpoints remain on disk.")
            raise

