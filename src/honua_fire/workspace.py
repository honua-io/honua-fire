"""Workspace boundary enforcement (rule R12)."""

from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["LEDGER_NAME", "Workspace", "open_workspace"]

LEDGER_NAME = "ledger.jsonl"


@dataclass(frozen=True)
class Workspace:
    """Single directory that agent-facing tools are permitted to write inside."""

    root: Path

    @property
    def ledger_path(self) -> Path:
        """Path to the workspace ledger file."""
        return self.root / LEDGER_NAME

    def resolve(self, relative: str | Path) -> Path:
        """Resolve a relative path strictly inside the workspace without creating it."""
        if not isinstance(relative, str | Path):
            raise ValueError("relative path must be a str or Path")
        raw = relative if isinstance(relative, str) else os.fspath(relative)
        if not raw or not raw.strip():
            raise ValueError("relative path must not be empty or only spaces")
        if "\\" in raw or "\x00" in raw:
            raise ValueError("relative path must not contain backslashes or NUL characters")
        if raw.startswith("~"):
            raise ValueError("relative path must not start with '~'")
        rel_path = Path(raw)
        if rel_path.is_absolute():
            raise ValueError("relative path must not be absolute")
        if ".." in rel_path.parts:
            raise ValueError("relative path must not contain '..'")
        candidate = self.root / rel_path
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                resolved = candidate.resolve(strict=False)
            else:
                raise ValueError(f"cannot resolve path {relative!r}: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            raise ValueError("resolved path escapes workspace root")
        if resolved == self.root:
            raise ValueError("resolved path must not name workspace root itself")
        return resolved


def open_workspace(root: Path) -> Workspace:
    """Open an existing directory as a workspace without creating anything."""
    if not isinstance(root, Path):
        raise ValueError("workspace root must be a Path")
    if not root.is_dir():
        raise ValueError(f"workspace root is not an existing directory: {root}")
    return Workspace(root=root.resolve())
