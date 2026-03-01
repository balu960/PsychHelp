"""Launcher for sandboxed Python: read code from stdin, exec with safe globals. Run as: python -m app.tools.run_restricted."""
from pyprojroot import here

root_dir = here()

import sys

# Allowed modules (whitelist)
_ALLOWED = frozenset({"math", "datetime", "json", "random", "statistics", "decimal", "fractions", "zoneinfo"})


def _safe_import(name, *args, **kwargs):
    if name in _ALLOWED:
        return __import__(name, *args, **kwargs)
    raise ImportError(f"Import of '{name}' is not allowed in this sandbox.")


def main():
    safe_builtins = {
        "print": print,
        "len": len,
        "range": range,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "round": round,
        "sorted": sorted,
        "map": map,
        "filter": filter,
        "zip": zip,
        "enumerate": enumerate,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "ZeroDivisionError": ZeroDivisionError,
        "__import__": _safe_import,
    }
    code = sys.stdin.read()
    exec(code, safe_builtins)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(repr(e), file=sys.stderr)
        sys.exit(1)
