"""Resume only compatible local checkpoints and revalidate the research contract."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from pipeline.checkpoints import load_resume_checkpoint
from pipeline.contracts import StageError
from pipeline.source_contract import source_index, validate_review, revision_feedback, validate_grounded_specs, bind_research_contract
from test_source_contract import ANCHORED_SPECS, PAGES, REVIEW, GROUNDED_BLUEPRINT


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.current = {
            "source_sha256": "test-checksum",
            "model": "test-model",
            "source_review_model": "test-model",
            "source_contract_version": "source_ids_v1",
            "rendered_pdf_pages": [],
        }
        self.previous = {
            **self.current, "status": "failed",
            "specification_attempts": [{"attempt": 1, "grounded_fact_count": 2}],
        }
        self.index = source_index(PAGES)
        self.write("report.json", self.previous)
        self.write("source-index.json", self.index)
        self.write("specs-attempt-1.json", ANCHORED_SPECS)

    def write(self, name, data):
        (self.directory / name).write_text(json.dumps(data), encoding="utf-8")

    def load(self):
        return load_resume_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_valid_historical_extraction_checkpoint(self):
        plan = self.load()
        self.assertEqual(plan.mode, "grounded_extraction")
        self.assertEqual(plan.attempt, 1)
        self.assertEqual(plan.specs["facts"][0]["source"]["quote"], PAGES[1])

    def test_different_pdf_model_or_image_selection_rejected(self):
        for field, value in (("source_sha256", "other"), ("model", "other"), ("rendered_pdf_pages", [2])):
            original = self.current[field]
            self.current[field] = value
            with self.subTest(field=field), self.assertRaises(StageError):
                self.load()
            self.current[field] = original

    def test_altered_index_rejected(self):
        self.write("source-index.json", {})
        with self.assertRaises(StageError):
            self.load()

    def test_rejected_extraction_cannot_be_resumed(self):
        self.previous["specification_attempts"][0]["status"] = "revision_required"
        self.write("report.json", self.previous)
        with self.assertRaises(StageError):
            self.load()

    def test_no_local_grounding_checkpoint_rejected(self):
        del self.previous["specification_attempts"][0]["grounded_fact_count"]
        self.write("report.json", self.previous)
        with self.assertRaises(StageError):
            self.load()

    def test_resume_revalidates_source_ids(self):
        invalid = copy.deepcopy(ANCHORED_SPECS)
        invalid["facts"][0]["source_ids"] = ["P999-S999"]
        self.write("specs-attempt-1.json", invalid)
        with self.assertRaises(StageError):
            self.load()

    def test_blocked_prior_run_cannot_be_resumed(self):
        self.previous["status"] = "blocked_specification"
        self.write("report.json", self.previous)
        with self.assertRaises(StageError):
            self.load()

    def pending_revision(self):
        self.previous["specification_attempts"][0]["status"] = "revision_required"
        self.write("report.json", self.previous)
        review = {**REVIEW, "issues": [
            {"description": "Qualify a theoretical claim, without changing the forward computation.", "source_ids": ["P002-S001"]}
        ]}
        self.write("review-attempt-1.json", validate_review(review, ANCHORED_SPECS, PAGES, require_source_ids=True))

    def test_pending_revision_resumes_at_attempt_two(self):
        self.pending_revision()
        plan = load_resume_checkpoint(self.directory, self.current, self.index, PAGES)
        self.assertEqual(plan.mode, "pending_revision")
        self.assertEqual(plan.attempt, 2)
        self.assertEqual(plan.review["status"], "revision_required")
        feedback = revision_feedback(plan.specs, plan.review)
        self.assertEqual(feedback["review"]["supported_fact_ids"], ["F1", "F2"])
        self.assertEqual(feedback["review"]["issues"][0]["source_ids"], ["P002-S001"])
        self.assertNotIn("source", feedback["prior_specs"]["facts"][0])
        self.assertNotIn("sources", feedback["review"]["issues"][0])

    def test_pending_revision_requires_matching_rejected_review(self):
        self.pending_revision()
        self.write("review-attempt-1.json", REVIEW)
        with self.assertRaises(StageError):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_pending_revision_cannot_extend_revision_budget(self):
        self.pending_revision()
        self.previous["specification_attempts"][0]["attempt"] = 2
        self.write("report.json", self.previous)
        self.write("specs-attempt-2.json", ANCHORED_SPECS)
        with self.assertRaises(StageError):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)



    def accepted(self, blueprint=False, manifest=True):
        grounded = validate_grounded_specs(ANCHORED_SPECS, PAGES, require_source_ids=True)
        review = validate_review(REVIEW, grounded, PAGES, require_source_ids=True)
        self.previous["specification_review"] = "model_review_accepted"
        self.previous["specification_attempts"][0]["status"] = "model_review_accepted"
        self.write("review-attempt-1.json", review)
        self.write("specs.json", grounded)
        self.write("spec-review.json", review)
        if blueprint:
            self.write("blueprint.json", bind_research_contract(copy.deepcopy(GROUNDED_BLUEPRINT), grounded))
        if manifest:
            self.previous["checkpoint_sha256"] = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.directory.glob("*.json") if path.name != "report.json"
            }
        self.write("report.json", self.previous)

    def test_accepted_review_resume(self):
        self.accepted()
        plan = load_resume_checkpoint(self.directory, self.current, self.index, PAGES)
        self.assertEqual(plan.mode, "accepted_review")
        self.assertEqual(plan.review["status"], "model_review_accepted")
        self.assertIsNone(plan.blueprint)

    def test_accepted_blueprint_resume(self):
        self.accepted(blueprint=True)
        plan = load_resume_checkpoint(self.directory, self.current, self.index, PAGES)
        self.assertEqual(plan.mode, "accepted_blueprint")
        self.assertEqual(plan.blueprint["research_contract"]["facts"], plan.specs["facts"])

    def test_changed_blueprint_digest_rejected(self):
        self.accepted(blueprint=True)
        self.write("blueprint.json", GROUNDED_BLUEPRINT)
        with self.assertRaisesRegex(StageError, "digest mismatch"):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_legacy_blueprint_missing_research_contract_rejected(self):
        self.accepted(blueprint=True, manifest=False)
        self.write("blueprint.json", GROUNDED_BLUEPRINT)
        with self.assertRaisesRegex(StageError, "research contract"):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_unaccepted_review_cannot_be_promoted_by_report(self):
        self.accepted(manifest=False)
        self.write("review-attempt-1.json", {**REVIEW, "issues": [
            {"description": "Unresolved scope"}
        ]})
        with self.assertRaisesRegex(StageError, "not accepted"):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_accepted_spec_files_must_agree(self):
        self.accepted(manifest=False)
        altered = validate_grounded_specs(ANCHORED_SPECS, PAGES, require_source_ids=True)
        altered["facts"][0]["statement"] = "changed"
        self.write("specs.json", altered)
        with self.assertRaisesRegex(StageError, "differ"):
            load_resume_checkpoint(self.directory, self.current, self.index, PAGES)
