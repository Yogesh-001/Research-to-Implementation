"""
Legacy subprocess runner for trusted, reviewed code only.
This is NOT a security sandbox.
"""

import sys
import tempfile
import subprocess
import time
from pathlib import Path

class SandboxResult:
    """Stores the execution trace and result of sandboxed code."""
    def __init__(self, exit_code: int, stdout: str, stderr: str, duration: float, error_message: str | None = None):
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.duration = duration
        self.error_message = error_message

    def is_success(self) -> bool:
        return self.exit_code == 0

    def summary(self) -> str:
        if self.is_success():
            return f"SUCCESS (executed in {self.duration:.2f}s)"
        else:
            reason = self.error_message or "Runtime Error"
            return f"FAILED (exit code {self.exit_code} in {self.duration:.2f}s): {reason}"

class CodeSandbox:
    """Runs explicitly trusted code with the caller's permissions. Not isolation."""

    def __init__(self, work_dir: Path | None = None, *, allow_trusted_code=False):
        self.work_dir = work_dir
        self.allow_trusted_code = allow_trusted_code

    def execute(self, code: str, timeout: float = 30.0) -> SandboxResult:
        """
        Write code to a temporary python file, run it in a subprocess,
        and measure stdout, stderr, and execution time.
        """
        if not self.allow_trusted_code:
            raise PermissionError("Subprocess execution is disabled for untrusted code.")
        # Create temp file in work_dir or system default
        dir_path = str(self.work_dir) if self.work_dir else None
        
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False, dir=dir_path) as temp_file:
            temp_file.write(code)
            temp_file_path = Path(temp_file.name)

        start_time = time.perf_counter()
        try:
            # Run using the same python executable as current runtime
            result = subprocess.run(
                [sys.executable, str(temp_file_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace"
            )
            duration = time.perf_counter() - start_time
            return SandboxResult(
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                duration=duration
            )
        except subprocess.TimeoutExpired as e:
            duration = time.perf_counter() - start_time
            # Return stdout/stderr collected so far
            stdout = e.stdout if isinstance(e.stdout, str) else (e.stdout.decode("utf-8", errors="replace") if e.stdout else "")
            stderr = e.stderr if isinstance(e.stderr, str) else (e.stderr.decode("utf-8", errors="replace") if e.stderr else "")
            return SandboxResult(
                exit_code=-1,
                stdout=stdout,
                stderr=stderr,
                duration=duration,
                error_message=f"Timeout expired after {timeout} seconds."
            )
        except Exception as e:
            duration = time.perf_counter() - start_time
            return SandboxResult(
                exit_code=-2,
                stdout="",
                stderr="",
                duration=duration,
                error_message=str(e)
            )
        finally:
            # Cleanup temp file
            try:
                if temp_file_path.exists():
                    temp_file_path.unlink()
            except OSError:
                pass