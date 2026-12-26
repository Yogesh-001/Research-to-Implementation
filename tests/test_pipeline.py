"""Mocked-provider integration tests; requires installed project dependencies."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_contracts import CODE
from test_source_contract import PAGES, SPECS, REVIEW, GROUNDED_BLUEPRINT, ANCHORED_SPECS
from pipeline.contracts import StageError

HAS_DEPS = all(importlib.util.find_spec(name) for name in ("openai", "chromadb", "pymupdf", "dotenv"))


@unittest.skipUnless(HAS_DEPS, "Install requirements.txt for mocked integration tests")
class PipelineTests(unittest.TestCase):
    def test_analyst_provider_failure_is_not_a_spec(self):
        from pipeline.agents.research_analyst import ResearchAnalystAgent
        with patch("pipeline.agents.research_analyst.get_openai_client") as client:
            client.return_value.chat.completions.create.side_effect = RuntimeError("sensitive details")
            agent = ResearchAnalystAgent()
            with self.assertRaises(StageError) as ctx:
                agent.analyze_paper(["paper"])
            self.assertNotIn("sensitive details", str(ctx.exception))

    def test_architect_empty_response_is_not_a_blueprint(self):
        from pipeline.agents.software_architect import SoftwareArchitectAgent
        with patch("pipeline.agents.software_architect.get_openai_client") as client, patch(
            "pipeline.agents.software_architect.KnowledgeBase"
        ) as kb:
            kb.return_value.query.return_value = [{"id": "test", "metadata": {}, "content": "pattern"}]
            client.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps(
                {"model_name": "Demo", "classes": []}
            )
            with self.assertRaises(StageError):
                SoftwareArchitectAgent().design_blueprint(SPECS)

    def test_reviewer_provider_response_is_checked(self):
        from pipeline.agents.specification_reviewer import SpecificationReviewerAgent
        with patch("pipeline.agents.specification_reviewer.get_openai_client") as client:
            client.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps(REVIEW)
            result = SpecificationReviewerAgent().review(SPECS, PAGES)
            self.assertEqual(result["status"], "model_review_accepted")
            msg = client.return_value.chat.completions.create.call_args.kwargs["messages"][1]["content"]
            self.assertIn(PAGES[1], msg[0]["text"])

    def run_mocked(self, reviews, expect_failure=False, specs=None):
        import pipeline.orchestrator as module
        with tempfile.TemporaryDirectory() as directory, patch.object(module, "OUTPUT_DIR", Path(directory)), patch.object(
            module, "ResearchAnalystAgent"
        ) as analyst, patch.object(module, "SpecificationReviewerAgent") as reviewer, patch.object(
            module, "SoftwareArchitectAgent"
        ) as architect, patch.object(module, "CodeEngineerAgent") as engineer, patch.object(module, "PDFIngestion") as pdf:
            source = Path(directory) / "paper.pdf"
            source.write_bytes(b"synthetic mocked document")
            analyst.return_value.analyze_paper.side_effect = specs or [ANCHORED_SPECS, ANCHORED_SPECS]
            reviewer.return_value.review.side_effect = reviews
            architect.return_value.design_blueprint.return_value = copy.deepcopy(GROUNDED_BLUEPRINT)
            engineer.return_value.generate_code.return_value = CODE
            pdf.return_value.__enter__.return_value.get_ingestion_payload.return_value = {
                "pages": PAGES, "page_images": [], "image_pages": [], "page_count": len(PAGES)
            }
            orchestrator = module.ResearchToCodeOrchestrator(log_callback=MagicMock())
            if expect_failure:
                with self.assertRaises(StageError):
                    orchestrator.run(source)
                reports = list(Path(directory).glob("*/report.json"))
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertEqual(report["status"], "blocked_specification")
                architect.return_value.design_blueprint.assert_not_called()
                engineer.return_value.generate_code.assert_not_called()
                self.assertFalse(list(Path(directory).glob("*/implementation.py.txt")))
            else:
                state = orchestrator.run(source)
                report = json.loads(state.report_path.read_text(encoding="utf-8"))
                self.assertFalse(state.success)
                self.assertFalse(report["runtime_executed"])
                self.assertFalse(report["mathematically_verified"])
                self.assertEqual(report["status"], "generated_unverified")
                self.assertEqual(report["specification_review"], "model_review_accepted")
                self.assertEqual(state.output_path.read_text(), CODE)
                self.assertEqual(report["text_pages_supplied"], 2)
                self.assertEqual(report["input_mode"], "text_only")
                self.assertEqual(report["rendered_pdf_pages"], [])
                self.assertTrue((state.output_path.parent / "source-index.json").exists())
                self.assertEqual(state.specs["facts"][0]["source"]["quote"], PAGES[1])
                self.assertTrue((state.output_path.parent / "spec-review.json").exists())
                engineer.return_value.repair_code.assert_not_called()
            return report, analyst.return_value.analyze_paper.call_count

    def test_orchestrator_saves_explicit_unverified_report(self):
        report, calls = self.run_mocked([REVIEW])
        self.assertEqual(calls, 1)
        self.assertEqual(len(report["specification_attempts"]), 1)

    def test_one_revision_then_generation(self):
        rejected = {**REVIEW, "issues": [{"description": "Incorrect interpretation"}]}
        report, calls = self.run_mocked([rejected, REVIEW])
        self.assertEqual(calls, 2)
        self.assertEqual(report["specification_attempts"][0]["status"], "revision_required")

    def test_two_rejections_stop_without_generation(self):
        rejected = {**REVIEW, "issues": [{"description": "Incorrect interpretation"}]}
        report, calls = self.run_mocked([rejected, rejected], expect_failure=True)
        self.assertEqual(calls, 2)
        self.assertEqual(report["specification_review"], "blocked")

    def test_fake_anchor_retried_before_review(self):
        bad = copy.deepcopy(ANCHORED_SPECS)
        bad["facts"][0]["source_ids"] = ["P999-S001"]
        report, calls = self.run_mocked([REVIEW], specs=[bad, ANCHORED_SPECS])
        self.assertEqual(calls, 2)
        self.assertEqual(report["specification_attempts"][0]["status"], "invalid_source_contract")
