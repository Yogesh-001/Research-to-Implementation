"""Static candidate screening. Never imports or executes generated code."""

from pipeline.contracts import StageError, require_code


class ValidationCriticAgent:
    def validate_code(self, code, blueprint=None):
        try:
            require_code(code, blueprint)
        except StageError as exc:
            status = "invalid"
            detail = str(exc)
        else:
            status = "generated_unverified"
            detail = "Structural checks passed. Runtime and mathematical correctness have not been verified."
        return {
            "success": False,
            "status": status,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "duration": 0.0,
            "error_analysis": detail,
        }
