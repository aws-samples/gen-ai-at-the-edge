"""Canonical document and artifact identities."""

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical_sha256(value: Any) -> str:
    data = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(data).hexdigest()


def admitted_pdf(
    path: Path,
    allowed_dir: Path,
    expected_sha256: str,
    max_bytes: int = 5 * 1024 * 1024,
) -> Path:
    path = Path(path).resolve(strict=True)
    allowed = Path(allowed_dir).resolve(strict=True)
    if path != allowed and allowed not in path.parents:
        raise PermissionError("Source path is outside admitted directory")
    if (
        path.suffix.lower() != ".pdf"
        or not path.is_file()
        or path.stat().st_size > max_bytes
    ):
        raise ValueError("Source is not an admitted PDF")
    if sha256_file(path) != expected_sha256:
        raise PermissionError("Document SHA-256 mismatch")
    return path
