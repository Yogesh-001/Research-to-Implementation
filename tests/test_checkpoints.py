"""Resume is restricted to compatible, locally grounded, unreviewed checkpoints."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from pipeline.checkpoints import load_extraction_checkpoint
from pipeline.contracts import StageError
from pipeline.source_contract import source_index
from test_source_contract import ANCHORED_SPECS, PAGES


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
        return load_extraction_checkpoint(self.directory, self.current, self.index, PAGES)

    def test_valid_historical_extraction_checkpoint(self):
        attempt, grounded = self.load()
        self.assertEqual(attempt, 1)
        self.assertEqual(grounded["facts"][0]["source"]["quote"], PAGES[1])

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
