"""Shared utility functions for scripts."""

import re
from pathlib import Path


def next_sequential_dir(parent: Path, prefix: str) -> Path:
    """Find next sequential directory: parent/prefix_1, prefix_2, ...

    Scans existing ``prefix_N`` entries under *parent* and returns
    ``parent / prefix_{max+1}``.
    """
    max_index = 0
    if parent.exists():
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
        for entry in parent.iterdir():
            match = pattern.fullmatch(entry.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
    return parent / f"{prefix}_{max_index + 1}"
