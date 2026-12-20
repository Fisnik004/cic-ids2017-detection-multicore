"""Run the complete pipeline in order. Each stage can also be run on its own.

  python scripts/run_all.py            # everything (revision pipeline, about 5-6 h on a 4-core laptop)
  python scripts/run_all.py --skip-benchmarks

Revision 1 pipeline: validation-based selection, 5 seeds x 2 split protocols, paired statistics,
grouped SHAP, controlled benchmarks and figures. The "paper" stage runs only where the manuscript
sources (report/, not in the public repository) are present. v1 scripts are kept as scripts/*_v1.py,
and v1 results are in results_v1/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("prepare", ["scripts/01_prepare_data.py"]),
    ("experiments", ["scripts/02_experiments.py"]),
    ("explain", ["scripts/03_explain.py"]),
    ("benchmarks", ["scripts/04_benchmarks.py"]),
    ("figures", ["scripts/05_figures.py"]),
    ("paper", ["report/build_revision.py"]),
]
STAGES = [s for s in STAGES if (ROOT / s[1][0]).exists()]   # report/ is not in the public repository


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-benchmarks", action="store_true")
    ap.add_argument("--only", nargs="+", choices=[s for s, _ in STAGES])
    args = ap.parse_args()
    for name, cmd in STAGES:
        if args.only and name not in args.only:
            continue
        if args.skip_benchmarks and name == "benchmarks":
            continue
        t = time.perf_counter()
        print(f"=== {name} ===", flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"=== {name} done in {time.perf_counter() - t:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
