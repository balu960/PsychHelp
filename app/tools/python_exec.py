"""Safe Python execution: run user code in a subprocess with restricted builtins and timeout."""
from pyprojroot import here

root_dir = here()

import logging
import subprocess
import sys

log = logging.getLogger("app.tools.python_exec")

DEFAULT_TIMEOUT = 5


def execute_python(code: str, timeout_sec: float | None = None) -> dict:
    """
    Run user code in a subprocess with restricted builtins and timeout.
    Returns {"stdout": str, "stderr": str, "error": str | None, "timed_out": bool}.
    """
    timeout_sec = timeout_sec if timeout_sec is not None else DEFAULT_TIMEOUT
    code = (code or "").strip()
    if not code:
        return {"stdout": "", "stderr": "", "error": "No code provided", "timed_out": False}

    try:
        result = subprocess.run(
            [sys.executable, "-m", "app.tools.run_restricted"],
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=str(root_dir),
        )
        return {
            "stdout": (result.stdout or "").strip(),
            "stderr": (result.stderr or "").strip(),
            "error": None if result.returncode == 0 else (result.stderr or f"Exit code {result.returncode}"),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        log.warning("Python exec timed out after %s s", timeout_sec)
        return {
            "stdout": "",
            "stderr": "",
            "error": f"Execution timed out after {timeout_sec} seconds",
            "timed_out": True,
        }
    except Exception as e:
        log.exception("Python exec failed: %s", e)
        return {
            "stdout": "",
            "stderr": "",
            "error": str(e),
            "timed_out": False,
        }
