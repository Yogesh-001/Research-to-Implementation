"""
Research-to-Code Orchestrator — CLI Entry Point.
Usage:
    python main.py <path-to-paper.pdf>
Example:
    python main.py microsoft_build_ai_blueprint.pdf
"""

import sys
import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure we're in the project root
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8')

from pipeline.orchestrator import ResearchToCodeOrchestrator
from pipeline.source_contract import parse_image_pages
from pipeline.contracts import StageError

def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Generate an unverified implementation candidate from a research PDF.")
    parser.add_argument("pdf_path")
    parser.add_argument("--image-pages", default="", help="Optional comma-separated PDF pages to render (maximum 3); default text-only.")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Resume the latest compatible extraction, accepted review or blueprint with the same PDF, model and image pages.")
    args = parser.parse_args()
    try:
        image_pages = parse_image_pages(args.image_pages)
    except ValueError as exc:
        parser.error(str(exc))
    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        parser.error(f"PDF file '{pdf_path}' does not exist.")

    # CLI callback function
    def log_callback(agent: str, msg: str):
        print(f"[{agent}] {msg}", flush=True)

    try:
        orchestrator = ResearchToCodeOrchestrator(log_callback=log_callback)
        state = orchestrator.run(pdf_path, image_pages=image_pages, resume_from=args.resume)
        
        print("\n" + "=" * 60)
        print("  Pipeline Execution Summary")
        print("=" * 60)
        print(f"  Model Name:         {state.specs.get('model_name', 'Unknown')}")
        print(f"  Status:             {state.status}")
        print(f"  Spec review:        {state.spec_review.get('status', 'not_run')}")
        print(f"  Grounded facts:     {len(state.specs.get('facts', []))}")
        print("  Runtime/Math:       NOT VERIFIED")
        if state.output_path:
            print(f"  Generated Code:     {state.output_path.resolve()}")
        print("=" * 60)
        
        print(f"  Report:             {state.report_path.resolve()}")
            
    except KeyboardInterrupt:
        print("\nPipeline interrupted; see the saved run directory for any completed checkpoint.")
        sys.exit(130)
    except StageError as e:
        print(f"\nPipeline stopped: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nCRITICAL: Pipeline failed: {type(e).__name__}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
