"""
Research-to-Code Orchestrator — CLI Entry Point.
Usage:
    python main.py <path-to-paper.pdf>
Example:
    python main.py microsoft_build_ai_blueprint.pdf
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure we're in the project root
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8')

from pipeline.orchestrator import ResearchToCodeOrchestrator

def main():
    load_dotenv()
    
    if len(sys.argv) < 2:
        print("Error: Missing PDF file path.")
        print("Usage: python main.py <path-to-paper.pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"Error: File '{pdf_path}' does not exist.")
        sys.exit(1)

    # CLI callback function
    def log_callback(agent: str, msg: str):
        color_map = {
            "System": "\033[94m",             # Blue
            "PDF Ingestion": "\033[96m",      # Cyan
            "Research Analyst": "\033[93m",   # Yellow
            "Software Architect": "\033[95m", # Magenta
            "Code Engineer": "\033[92m",      # Green
            "Validation Critic": "\033[91m",   # Red
        }
        reset = "\033[0m"
        color = color_map.get(agent, "")
        
        # Strip color coding if the console doesn't support it or if it's Windows cmd without ANSI enabled
        # In python on windows, we can just print standard text or colored text
        print(f"{color}[{agent}]{reset} {msg}")

    orchestrator = ResearchToCodeOrchestrator(log_callback=log_callback)
    
    try:
        state = orchestrator.run(pdf_path, max_healing_retries=3)
        
        print("\n" + "=" * 60)
        print("  Pipeline Execution Summary")
        print("=" * 60)
        print(f"  Model Name:         {state.specs.get('model_name', 'Unknown')}")
        print(f"  Success:            {'PASSED' if state.success else 'FAILED'}")
        print(f"  Retries Used:       {state.retries_used}")
        if state.output_path:
            print(f"  Generated Code:     {state.output_path.resolve()}")
        print("=" * 60)
        
        if not state.success:
            sys.exit(2)
            
    except Exception as e:
        print(f"\nCRITICAL: Pipeline crashed with unhandled exception: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()