"""Mocked-provider integration tests; requires installed project dependencies."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_contracts import SPECS, BLUEPRINT, CODE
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
                agent.analyze_paper("paper")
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

    def test_orchestrator_saves_explicit_unverified_report(self):
        import pipeline.orchestrator as module
        with tempfile.TemporaryDirectory() as directory, patch.object(module, "OUTPUT_DIR", Path(directory)), patch.object(
            module, "ResearchAnalystAgent"
        ) as analyst, patch.object(module, "SoftwareArchitectAgent") as architect, patch.object(
            module, "CodeEngineerAgent"
        ) as engineer, patch.object(module, "PDFIngestion") as pdf:
            analyst.return_value.analyze_paper.return_value = SPECS
            architect.return_value.design_blueprint.return_value = BLUEPRINT
            engineer.return_value.generate_code.return_value = CODE
            pdf.return_value.__enter__.return_value.get_ingestion_payload.return_value = {
                "text": "paper", "page_images": [], "page_count": 1
            }
            state = module.ResearchToCodeOrchestrator(log_callback=MagicMock()).run("paper.pdf")
            report = json.loads(state.report_path.read_text())
            self.assertFalse(state.success)
            self.assertFalse(report["runtime_executed"])
            self.assertFalse(report["mathematically_verified"])
            self.assertEqual(report["status"], "generated_unverified")
            self.assertEqual(state.output_path.read_text(), CODE)
            engineer.return_value.repair_code.assert_not_called()
            analyst.return_value.analyze_paper.return_value = {}
            with self.assertRaises(StageError):
                module.ResearchToCodeOrchestrator(log_callback=MagicMock()).run("paper.pdf")
