#!/usr/bin/env python3
"""Regenerate Paper #1 main Figures 1-5 from results/ into outputs/figures/."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    for i in range(1, 6):
        script = HERE / f"make_p1_chemsci_fig{i}.py"
        print(f"Running {script.name}...", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
