#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FrameLift Studio desktop launcher.

This small native launcher starts the bundled local Python runtime and the
local service supervisor. The UI is then shown in Edge application mode.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    py = root / "torch_interp" / "python" / "python.exe"
    start = root / "start_all.py"
    if not start.is_file():
        return 2
    command = [str(py if py.is_file() else sys.executable), str(start), "--desktop"]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    log_dir = root / "webui_work"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / "desktop_launcher.log"
    flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0
    try:
        with log.open("w", encoding="utf-8", errors="replace") as fh:
            subprocess.Popen(
                command,
                cwd=str(root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                close_fds=True,
            )
    except OSError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
