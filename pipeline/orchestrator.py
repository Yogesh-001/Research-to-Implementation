"""Paper-to-implementation generation with explicit verification status."""

import json
from pathlib import Path
from typing import Callable
from uuid import uuid4

from config import OUTPUT_DIR, get_model_name
from pipeline.contracts import StageError, require_specs, require_blueprint
from pipeline.pdf_ingestion import PDFIngestion
from pipeline.agents import (
    ResearchAnalystAgent, SoftwareArchitectAgent, CodeEngineerAgent,
    ValidationCriticAgent,
)


class PipelineState:
    def __init__(self):
        self.filename = ""
        self.specs = {}
        self.blueprint = {}
        self.generated_code = ""
        self.final_code = ""
        self.validation_history = []
        self.success = False  # Reserved for independent verification.
        self.status = "pending"
        self.retries_used = 0
        self.output_path = None
        self.report_path = None


class ResearchToCodeOrchestrator:
    def __init__(self, log_callback: Callable[[str, str], None] | None = None):
        self.log_callback = log_callback
        self.analyst = ResearchAnalystAgent()
        self.architect = SoftwareArchitectAgent()
        self.engineer = CodeEngineerAgent()
        self.critic = ValidationCriticAgent()

    def _log(self, agent, msg):
        if self.log_callback:
            self.log_callback(agent, msg)
        else:
            print(f"[{agent}] {msg}")

    def run(self, pdf_path: str | Path) -> PipelineState:
        state = PipelineState()
        pdf_path = Path(pdf_path)
        state.filename = pdf_path.name
        self._log("PDF Ingestion", f"Reading {pdf_path.name}...")
        with PDFIngestion(pdf_path) as pdf:
            payload = pdf.get_ingestion_payload(max_pages=3)
        self._log("Research Analyst", "Extracting paper specifications...")
        state.specs = require_specs(self.analyst.analyze_paper(payload["text"], payload["page_images"]))
        self._log("Software Architect", "Designing blueprint with retrieved reference patterns...")
        state.blueprint = require_blueprint(self.architect.design_blueprint(state.specs))
        self._log("Code Engineer", "Generating PyTorch candidate...")
        state.generated_code = self.engineer.generate_code(state.blueprint)
        state.final_code = state.generated_code
        self._log("Validation Critic", "Checking structure without executing the candidate...")
        result = self.critic.validate_code(state.final_code, state.blueprint)
        state.validation_history.append(result)
        if result["status"] != "generated_unverified":
            raise StageError("Validation Critic", result["error_analysis"])
        state.status = result["status"]
        # Model-generated names must not control filesystem paths.
        directory = OUTPUT_DIR / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        state.output_path = directory / "implementation.py.txt"
        state.report_path = directory / "report.json"
        state.output_path.write_text(state.final_code, encoding="utf-8")
        for filename, value in (
            ("specs.json", state.specs),
            ("blueprint.json", state.blueprint),
            ("report.json", {
                "status": state.status,
                "success": False,
                "runtime_executed": False,
                "mathematically_verified": False,
                "source_pdf": state.filename,
                "model": get_model_name(),
                "paper_pages": payload["page_count"],
                "text_characters_supplied": min(len(payload["text"]), 10000),
                "rendered_pages_supplied": len(payload["page_images"]),
                "static_checks": result,
            }),
        ):
            (directory / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")
        self._log("System", f"Generated an unverified candidate. Artifacts: {directory}")
        return state
