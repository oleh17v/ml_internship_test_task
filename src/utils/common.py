"""Shared paths, file hashes and the task's detector size limit."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_SIZE = 1280


def project_path(path):
    """Resolve a relative path against the project root."""
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def digest(path):
    """Hash a file without loading an entire video into memory."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_parameter_limit(model):
    """Count all parameters, including frozen ones, against the strict limit."""
    count = sum(parameter.numel() for parameter in model.parameters())
    if count >= 500_000:
        raise ValueError(f"Task limit violated: {count:,} parameters; must be <500,000")
    return count
