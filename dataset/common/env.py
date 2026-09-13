import os
from pathlib import Path


def resolve_env_var_path(var: str) -> Path:
    value = os.getenv(var)
    if value is None:
        raise RuntimeError(f"Missing {var} in environment")
    path = Path(value)
    if not path.exists():
        raise RuntimeError(f"{var} points at a missing path: {path}")
    return path
