"""
Node 3: Code Engineer Agent.
Generates complete, runnable PyTorch implementations from blueprints, and performs self-repair when errors occur.
"""

import json
from typing import Dict, Any
from config import get_openai_client, get_model_name
from pipeline.api_transport import request_chat_completion
from pipeline.contracts import require_blueprint, require_code, request_error

class CodeEngineerAgent:
    """Engineer that generates PyTorch code and repairs it based on compiler/critic feedback."""

    def __init__(self):
        self.client = get_openai_client()
        self.model = get_model_name()

    def generate_code(self, blueprint: Dict[str, Any]) -> str:
        """
        Generate a complete PyTorch implementation file from a designed blueprint.
        Includes a self-contained execution check in the `if __name__ == '__main__':` block.
        """
        require_blueprint(blueprint)
        system_prompt = (
            "You are an elite PyTorch Deep Learning Engineer.\n"
            "Your job is to translate a structured software architecture blueprint into complete, "
            "runnable PyTorch candidate code.\n\n"
            "Rules for code generation:\n"
            "1. Output ONLY runnable Python code. No markdown fences (do not wrap in ```python or ```). No explanations outside the code.\n"
            "2. Make the file fully self-contained. Include all required imports.\n"
            "3. Implement ALL classes and methods detailed in the blueprint. The attached research_contract is authoritative over blueprint paraphrases or familiar library defaults. Preserve formulas, rounding, variants, axes and specified constants. Do not use 'pass' or placeholders.\n"
            "4. Add comments and docstrings explaining mathematical operations and tensor shapes.\n"
            "5. Include a main guard block `if __name__ == '__main__':` that instantiates the main model, "
            "creates dummy input tensors with the exact dimensions specified, runs a forward pass, and prints the output shape."
        )

        user_content = (
            f"Here is the software blueprint:\n"
            f"{json.dumps(blueprint, indent=2)}\n\n"
            f"Write the PyTorch module source code."
        )

        try:
            response = request_chat_completion(self.client, "Code Engineer",
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=0.2
            )
            code = response.choices[0].message.content.strip()
            # Clean up markdown fences if the LLM outputted them despite instructions
            if code.startswith("```python"):
                code = code[9:]
            elif code.startswith("```"):
                code = code[3:]
            if code.endswith("```"):
                code = code[:-3]
        except Exception as exc:
            raise request_error("Code Engineer", exc) from None
        return require_code(code.strip(), blueprint)

    def repair_code(self, original_code: str, error_feedback: str) -> str:
        """
        Takes the failing original code and compiler/test error trace, and repairs the code.
        """
        system_prompt = (
            "You are an expert PyTorch Deep Learning Debugger.\n"
            "You will be given python code that failed execution and the corresponding error stack trace.\n"
            "Your job is to fix all compilation or runtime errors and output the complete, corrected code.\n\n"
            "Rules for code repair:\n"
            "1. Output ONLY the repaired Python code. No markdown fences. No explanations.\n"
            "2. Ensure the code is self-contained and retains the test execution block `if __name__ == '__main__':` so it can be re-validated."
        )

        user_content = (
            f"--- ORIGINAL FAILING CODE ---\n"
            f"{original_code}\n\n"
            f"--- ERROR TRACE ---\n"
            f"{error_feedback}\n\n"
            f"Analyze the error, fix the root cause, and output the entire corrected code."
        )

        try:
            response = request_chat_completion(self.client, "Code Engineer repair",
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=0.1
            )
            code = response.choices[0].message.content.strip()
            if code.startswith("```python"):
                code = code[9:]
            elif code.startswith("```"):
                code = code[3:]
            if code.endswith("```"):
                code = code[:-3]
        except Exception as exc:
            raise request_error("Code Engineer repair", exc) from None
        return require_code(code.strip())
