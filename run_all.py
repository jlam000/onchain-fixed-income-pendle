"""
Paper #19 — On-Chain Fixed-Income Term Structure:
Implied Yield Curves, Principal-Token (Pendle PT/YT) Pricing, and Carry Risk Premia.

run_all.py: Reproducible master pipeline.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def main() -> None:
    for script in [
        SCRIPTS / "01_fetch_all_data.py",
        SCRIPTS / "02_econometrics.py",
        SCRIPTS / "03_make_figures.py",
    ]:
        print(f"\n>>> Running {script.name} ...")
        subprocess.run([sys.executable, str(script)], cwd=str(ROOT), check=True)
    print("\nPaper #19 full pipeline completed successfully.")


if __name__ == "__main__":
    main()
