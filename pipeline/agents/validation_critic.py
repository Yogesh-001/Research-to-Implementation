"""
Node 4: Validation Critic Agent.
Executes generated code in the sandbox, captures errors, and analyzes stack traces to produce feedback.
"""

from typing import Dict, Any
from config import get_openai_client, get_model_name
from pipeline.sandbox import CodeSandbox

class ValidationCriticAgent:
    """Validator that runs code in the sandbox and analyzes runtimes/exceptions."""

    def __init__(self):
        self.client = get_openai_client()
        self.model = get_model_name()
        self.sandbox = CodeSandbox()

    def validate_code(self, code: str) -> Dict[str, Any]:
        """
        Run code in the sandbox. If it fails, analyze the stdout/stderr to help the repair loop.
        """
        result = self.sandbox.execute(code)
        
        if result.is_success():
            return {
                "success": True,
                "exit_code": 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "duration": result.duration,
                "error_analysis": "Code executed successfully without error."
            }

        # Code failed, let's analyze the failure
        error_info = f"Exit code: {result.exit_code}\n"
        if result.error_message:
            error_info += f"System Error: {result.error_message}\n"
        if result.stderr:
            error_info += f"Stderr trace:\n{result.stderr}\n"
        if result.stdout:
            error_info += f"Stdout trace:\n{result.stdout}\n"

        system_prompt = (
            "You are a Senior Deep Learning QA Engineer.\n"
            "Your job is to analyze python/PyTorch compilation and runtime stack traces and pinpoint the root cause of the error.\n"
            "Provide a concise, highly specific analysis explaining exactly which line failed, what the root cause is, "
            "and how to fix it (e.g. dimensional mismatch, invalid imports, device type mismatch)."
        )

        user_content = (
            f"Here is the failing code:\n\n{code}\n\n"
            f"Here is the execution output and errors:\n\n{error_info}\n\n"
            f"Pinpoint the bug and write a concise correction plan."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=0.1
            )
            analysis = response.choices[0].message.content.strip()
        except Exception as e:
            analysis = f"Failed to query LLM for error analysis: {e}"

        return {
            "success": False,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "duration": result.duration,
            "error_analysis": f"{analysis}\n\nOriginal Trace:\n{result.stderr or result.error_message}"
        }