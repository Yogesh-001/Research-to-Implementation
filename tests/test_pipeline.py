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

    def run_mocked(self, reviews, expect_failure=False, specs=None, expect_review_failure=False, resume=False):
        import pipeline.orchestrator as module
        with tempfile.TemporaryDirectory() as directory, patch.object(module, "OUTPUT_DIR", Path(directory)), patch.object(
            module, "ResearchAnalystAgent"
        ) as analyst, patch.object(module, "SpecificationReviewerAgent") as reviewer, patch.object(
            module, "SoftwareArchitectAgent"
        ) as architect, patch.object(module, "CodeEngineerAgent") as engineer, patch.object(module, "PDFIngestion") as pdf:
            source = Path(directory) / "paper.pdf"
            source.write_bytes(b"synthetic mocked document")
            analyst.return_value.analyze_paper.side_effect = specs or [ANCHORED_SPECS, ANCHORED_SPECS]
            reviewer.return_value.request_review.side_effect = [json.dumps(r) if isinstance(r, dict) else r for r in reviews]
            architect.return_value.design_blueprint.return_value = copy.deepcopy(GROUNDED_BLUEPRINT)
            engineer.return_value.generate_code.return_value = CODE
            pdf.return_value.__enter__.return_value.get_ingestion_payload.return_value = {
                "pages": PAGES, "page_images": [], "image_pages": [], "page_count": len(PAGES)
            }
            orchestrator = module.ResearchToCodeOrchestrator(log_callback=MagicMock())
            kwargs = {}
            if resume:
                # Reproduce a historical run where local grounding succeeded
                # but the provider/reviewer subsequently failed.
                from pipeline.source_contract import source_index
                old_run = Path(directory) / "old-run"
                old_run.mkdir()
                old_report = {
                    "status": "failed", "source_sha256": module._sha256(source),
                    "model": module.get_model_name(), "source_review_model": module.get_model_name(),
                    "source_contract_version": "source_ids_v1", "rendered_pdf_pages": [],
                    "specification_attempts": [{"attempt": 1, "grounded_fact_count": len(ANCHORED_SPECS["facts"])}],
                }
                if resume == "pending_revision":
                    old_report["specification_attempts"][0]["status"] = "revision_required"
                    pending = {**REVIEW, "issues": [{"description": "Qualify claim", "source_ids": ["P002-S001"]}]}
                    (old_run / "review-attempt-1.json").write_text(json.dumps(pending), encoding="utf-8")
                (old_run / "report.json").write_text(json.dumps(old_report), encoding="utf-8")
                (old_run / "source-index.json").write_text(json.dumps(source_index(PAGES)), encoding="utf-8")
                (old_run / "specs-attempt-1.json").write_text(json.dumps(ANCHORED_SPECS), encoding="utf-8")
                kwargs["resume_from"] = old_run
                before = (old_run / "report.json").read_bytes()
            if expect_failure or expect_review_failure:
                with self.assertRaises(StageError):
                    orchestrator.run(source, **kwargs)
                reports = [p for p in Path(directory).glob("*/report.json") if p.parent.name != "old-run"]
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertEqual(report["status"], "failed" if expect_review_failure else "blocked_specification")
                architect.return_value.design_blueprint.assert_not_called()
                engineer.return_value.generate_code.assert_not_called()
                self.assertFalse(list(Path(directory).glob("*/implementation.py.txt")))
            else:
                state = orchestrator.run(source, **kwargs)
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
                self.assertTrue(list(state.output_path.parent.glob("review-response-*.txt")))
                engineer.return_value.generate_code.assert_called_once()
            if resume:
                self.assertEqual((old_run / "report.json").read_bytes(), before)
            if resume == "pending_revision":
                self.assertEqual(report["resume_mode"], "pending_revision")
                self.assertEqual(analyst.return_value.analyze_paper.call_count, 1)
                feedback = analyst.return_value.analyze_paper.call_args.kwargs["feedback"]
                self.assertEqual(feedback["review"]["issues"][0]["description"], "Qualify claim")
                new_runs = [p.parent for p in Path(directory).glob("*/report.json") if p.parent.name != "old-run"]
                self.assertEqual(len(new_runs), 1)
                self.assertTrue((new_runs[0] / "review-attempt-1.json").exists())
                self.assertTrue((new_runs[0] / "specs-attempt-1.json").exists())
                self.assertTrue(report["specification_attempts"][0]["reused_review"])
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

    def test_schema_retry_does_not_repeat_extraction(self):
        malformed = copy.deepcopy(REVIEW)
        malformed["fact_checks"][0]["source_ids"] = {"wrong": "shape"}
        report, calls = self.run_mocked([malformed, REVIEW])
        self.assertEqual(calls, 1)
        requests = report["specification_attempts"][0]["review_requests"]
        self.assertEqual([r["status"] for r in requests], ["invalid_review_contract", "model_review_accepted"])

    def test_two_invalid_review_responses_stop(self):
        malformed = {"fact_checks": [], "issues": []}
        report, calls = self.run_mocked([malformed, malformed], expect_review_failure=True)
        self.assertEqual(calls, 1)
        self.assertEqual(report["failed_stage"], "Specification Reviewer")
        self.assertEqual(len(report["specification_attempts"][0]["review_requests"]), 2)

    def test_resume_reuses_extraction_but_requires_review(self):
        report, calls = self.run_mocked([REVIEW], resume=True)
        self.assertEqual(calls, 0)
        self.assertTrue(report["specification_attempts"][0]["reused_extraction"])
        self.assertEqual(report["specification_attempts"][0]["review_requests"][0]["status"], "model_review_accepted")

    def test_provider_error_not_retried_at_pipeline_level(self):
        report, calls = self.run_mocked([StageError("Specification Reviewer", "HTTP 429")], expect_review_failure=True)
        self.assertEqual(calls, 1)
        self.assertEqual(len(report["specification_attempts"][0]["review_requests"]), 1)


    def test_resume_pending_revision_skips_completed_review(self):
        report, calls = self.run_mocked([REVIEW], resume="pending_revision")
        self.assertEqual(calls, 1)
        self.assertEqual([a["attempt"] for a in report["specification_attempts"]], [1, 2])
        self.assertEqual(report["specification_attempts"][0]["status"], "revision_required")
        self.assertTrue(report["specification_attempts"][0]["reused_review"])
        self.assertEqual(len(report["specification_attempts"][1]["review_requests"]), 1)

    def test_revision_provider_failure_preserves_pending_review(self):
        report, calls = self.run_mocked(
            [], specs=[StageError("Research Analyst", "HTTP 503")],
            resume="pending_revision", expect_review_failure=True,
        )
        self.assertEqual(report["failed_stage"], "Research Analyst")
        self.assertEqual(calls, 1)
        self.assertEqual(len(report["specification_attempts"]), 1)
        self.assertTrue(report["specification_attempts"][0]["reused_review"])


    def test_resume_after_architect_failure_reuses_review(self):
        self._resume_after_stage_failure("architect")

    def test_resume_after_codegen_failure_reuses_blueprint(self):
        self._resume_after_stage_failure("engineer")

    def test_ctrl_c_persists_checkpoint_for_resume(self):
        self._resume_after_stage_failure("engineer", interrupted=True)

    def _resume_after_stage_failure(self, failing_stage, interrupted=False):
        import pipeline.orchestrator as module
        with tempfile.TemporaryDirectory() as directory, patch.object(
            module, "OUTPUT_DIR", Path(directory)
        ), patch.object(module, "ResearchAnalystAgent") as analyst, patch.object(
            module, "SpecificationReviewerAgent"
        ) as reviewer, patch.object(module, "SoftwareArchitectAgent") as architect, patch.object(
            module, "CodeEngineerAgent"
        ) as engineer, patch.object(module, "PDFIngestion") as pdf:
            source = Path(directory) / "paper.pdf"
            source.write_bytes(b"synthetic test document")
            analyst.return_value.analyze_paper.return_value = copy.deepcopy(ANCHORED_SPECS)
            reviewer.return_value.request_review.return_value = json.dumps(REVIEW)
            architect.return_value.design_blueprint.return_value = copy.deepcopy(GROUNDED_BLUEPRINT)
            engineer.return_value.generate_code.return_value = CODE
            pdf.return_value.__enter__.return_value.get_ingestion_payload.return_value = {
                "pages": PAGES, "page_images": [], "image_pages": [], "page_count": len(PAGES)
            }
            failed = (architect.return_value.design_blueprint if failing_stage == "architect"
                      else engineer.return_value.generate_code)
            failed.side_effect = KeyboardInterrupt() if interrupted else StageError("Mock", "HTTP 503")
            orchestrator = module.ResearchToCodeOrchestrator(log_callback=MagicMock())
            with self.assertRaises(KeyboardInterrupt if interrupted else StageError):
                orchestrator.run(source)
            old = next(Path(directory).glob("*/report.json"))
            old_bytes = old.read_bytes()
            report = json.loads(old_bytes)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["specification_review"], "model_review_accepted")
            self.assertTrue(report["checkpoint_sha256"]["spec-review.json"])
            failed.side_effect = None
            for agent in (analyst, reviewer, architect, engineer):
                agent.return_value.reset_mock()
            state = orchestrator.run(source, resume_from=old.parent)
            new_report = json.loads(state.report_path.read_text(encoding="utf-8"))
            self.assertEqual(new_report["status"], "generated_unverified")
            self.assertEqual(new_report["resume_mode"], "accepted_review" if failing_stage == "architect"
                             else "accepted_blueprint")
            self.assertFalse(new_report["mathematically_verified"])
            analyst.return_value.analyze_paper.assert_not_called()
            reviewer.return_value.request_review.assert_not_called()
            if failing_stage == "architect":
                architect.return_value.design_blueprint.assert_called_once()
            else:
                architect.return_value.design_blueprint.assert_not_called()
            engineer.return_value.generate_code.assert_called_once()
            self.assertEqual(old.read_bytes(), old_bytes)

    def test_clients_disable_sdk_retries_and_set_timeout(self):
        import config
        with patch.dict("os.environ", {
            "OPENAI_API_KEY": "test-key", "AZURE_OPENAI_API_KEY": "test-key",
            "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
            "LLM_REQUEST_TIMEOUT_SECONDS": "120"
        }), patch.object(config, "OpenAI") as openai, patch.object(config, "AzureOpenAI") as azure:
            with patch.object(config, "MODEL_PROVIDER", "openai"):
                config.get_openai_client()
                self.assertEqual(openai.call_args.kwargs["max_retries"], 0)
                self.assertEqual(openai.call_args.kwargs["timeout"], 120)
            with patch.object(config, "MODEL_PROVIDER", "azure"):
                config.get_openai_client()
                self.assertEqual(azure.call_args.kwargs["max_retries"], 0)
                self.assertEqual(azure.call_args.kwargs["timeout"], 120)

    def test_missing_api_key_rejected_before_client_creation(self):
        import config
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), patch.object(
            config, "MODEL_PROVIDER", "openai"
        ), patch.object(config, "OpenAI") as client:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                config.get_openai_client()
            client.assert_not_called()

    def test_architect_defers_retrieval_until_design(self):
        from pipeline.agents.software_architect import SoftwareArchitectAgent
        with patch("pipeline.agents.software_architect.get_openai_client"), patch(
            "pipeline.agents.software_architect.KnowledgeBase"
        ) as kb:
            SoftwareArchitectAgent()
            kb.assert_not_called()
