"""Run the full PD modeling pipeline end to end.

  python run_all.py            # default 64 MB sample per quarterly file
  python run_all.py --mb 128

Stages:
  pd_01_build_dataset.py   raw files -> pd_loans.parquet  (~20 min @ 64 MB)
  pd_02_train.py           train/compare/calibrate/save all models (~10 min)
  pd_03_report_assets.py   tables, figures, macros for report/pd_report.tex
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)} ===")
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=64)
    args = ap.parse_args()

    run("pd_01_build_dataset.py", "--mb", str(args.mb))
    run("pd_02_train.py")
    run("pd_03_report_assets.py")
    print("\nDone. Compile report/pd_report.tex (from the report/ directory).")
