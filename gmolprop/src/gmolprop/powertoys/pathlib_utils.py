"""Extends the stdlib 'pathlib' package."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def get_latest_folder(path: Path) -> Path | None:
    """Return the latest folder of a given path.

    Args:
        path (Path): A path with folders

    Returns:
        Path | None: The latest folder in the given if exists; otherwise None
    """
    if not path.is_dir():
        return None
    return max(path.glob('*/'), key=os.path.getmtime).resolve()
