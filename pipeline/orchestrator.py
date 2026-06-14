"""
Pipeline Orchestrator.
Maintains state, coordinates the sequential pipeline, handles the self-healing loops,
and invokes callbacks for real-time progress monitoring.
"""

import os
from pathlib import Path
from typing import Callable, Dict, Any, Tuple
from config import OUTPUT_DIR

from pipeline.pdf_ingestion import PDFIngestion
from pipeline.agents.research_analyst import ResearchAnalystAgent
from pipeline.agents.software_architect import SoftwareArchitectAgent
from pipeline.agents.code_engineer import CodeEngineerAgent
from pipeline.agents.validation_critic import ValidationCriticAgent

class PipelineState:
    """Tracks the state and output of the orchestrator run."""
    def __init__(self):
        self.filename: str = ""
        self.specs: Dict[str, Any] = {}
        self.blueprint: Dict[str, Any] = {}
        self.generated_code: str = ""
        self.final_code: str = ""
        self.validation_history: list = []
        self.success: bool = False
        self.retries_used: int = 0
        self.output_path: Path | None = None

class ResearchToCodeOrchestrator:
    """Manages the execution flow and self-healing loop of the multi-agent pipeline."""

    def __init__(self, log_callback: Callable[[str, str], None] | None = None):
        """
        log_callback: Optional function(agent_name, message) to print/stream logs.
        """
        self.log_callback = log_callback
        
        # Initialize agents
        self.analyst = ResearchAnalystAgent()
        self.architect = SoftwareArchitectAgent()
        self.engineer = CodeEngineerAgent()
        self.critic = ValidationCriticAgent()

    def _log(self, agent: str, msg: str):
        if self.log_callback:
            self.log_callback(agent, msg)
        else:
            print(f"[{agent}] {msg}")

    def run(self, pdf_path: str | Path, max_healing_retries: int = 3) -> PipelineState:
        """
        Runs the full pipeline end-to-end on the given PDF paper.
        """
        state = PipelineState()
        pdf_path = Path(pdf_path)
        state.filename = pdf_path.name
        
        self._log("System", f"Starting translation pipeline for {pdf_path.name}...")

        # Step 1: PDF Ingestion
        self._log("PDF Ingestion", "Opening PDF and extracting contents...")
        try:
            with PDFIngestion(pdf_path) as pdf:
                payload = pdf.get_ingestion_payload(max_pages=3)
            self._log("PDF Ingestion", f"Successfully extracted text ({len(payload['text'])} chars) and rendered {len(payload['page_images'])} pages.")
        except Exception as e:
            self._log("PDF Ingestion", f"CRITICAL ERROR: Ingestion failed: {e}")
            raise e

        # Step 2: Research Analyst
        self._log("Research Analyst", "Analyzing architecture and equations (including visual specs)...")
        state.specs = self.analyst.analyze_paper(payload["text"], payload["page_images"])
        model_name = state.specs.get("model_name", "model").replace(" ", "_").lower()
        self._log("Research Analyst", f"Done. Extracted specifications for model: '{state.specs.get('model_name')}'")

        # Step 3: Software Architect
        self._log("Software Architect", "Designing code blueprint using specifications and RAG patterns...")
        state.blueprint = self.architect.design_blueprint(state.specs)
        self._log("Software Architect", f"Done. Designed structural blueprint with {len(state.blueprint.get('classes', []))} class specifications.")

        # Step 4: Code Engineer (Initial Generation)
        self._log("Code Engineer", "Generating full PyTorch implementation...")
        code = self.engineer.generate_code(state.blueprint)
        state.generated_code = code
        state.final_code = code
        self._log("Code Engineer", "Initial codebase generated successfully. Ready for validation.")

        # Step 5: Self-Healing Validation Loop
        for attempt in range(max_healing_retries + 1):
            self._log("Validation Critic", f"Validation attempt {attempt + 1} starting in sandbox...")
            validation = self.critic.validate_code(state.final_code)
            
            # Record history
            state.validation_history.append({
                "attempt": attempt,
                "success": validation["success"],
                "exit_code": validation["exit_code"],
                "duration": validation["duration"],
                "stdout": validation["stdout"],
                "stderr": validation["stderr"],
                "error_analysis": validation["error_analysis"]
            })

            if validation["success"]:
                self._log("Validation Critic", "PASSED! Execution test completed successfully.")
                state.success = True
                state.retries_used = attempt
                break
            
            self._log("Validation Critic", f"FAILED! Error analyzed:\n{validation['error_analysis']}")
            
            # If we're out of retries, stop here
            if attempt == max_healing_retries:
                self._log("System", "Maximum self-healing retries reached. Validation failed.")
                state.success = False
                state.retries_used = max_healing_retries
                break

            # Attempt self-healing
            self._log("Code Engineer", "Attempting self-repair based on Critic's analysis...")
            state.final_code = self.engineer.repair_code(state.final_code, validation["error_analysis"])
            self._log("Code Engineer", "Repaired code generated. Submitting for re-validation.")

        # Step 6: Save Output
        out_filename = f"{model_name}.py"
        out_path = OUTPUT_DIR / out_filename
        
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(state.final_code)
            
        state.output_path = out_path
        self._log("System", f"Orchestrator run complete. Code saved to {out_path}")
        
        return state