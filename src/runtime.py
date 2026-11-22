"""Small helpers shared by the long-running scripts."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path


def keep_awake() -> None:
    """Stop Windows from sleeping while this process runs.

    No-op elsewhere: on macOS run the script under `caffeinate -i`; Linux
    servers (e.g. Azure) do not sleep.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def write_gz_atomic(path: Path, data: bytes) -> None:
    """Write gzipped bytes via a temp file, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(data)
    tmp.replace(path)
